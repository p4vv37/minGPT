"""
Full definition of a GPT Language Model, all of it in this single file.

References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math

import torch
import torch.nn as nn
from torch.nn import functional as F

from mingpt.cache import PagePool, PagedCache, PrefixCache
from mingpt.utils import CfgNode as CN

# -----------------------------------------------------------------------------

class NewGELU(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

def rope_angles(positions, head_size):
    """One rotation frequency per adjacent pair of coordinates."""
    if head_size % 2:
        raise ValueError("RoPE requires an even head size")
    pairs = torch.arange(0, head_size, 2, device=positions.device)
    frequencies = 10000.0 ** (-pairs / head_size)
    angles = positions[:, None, None] * frequencies
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate each (a, b) pair independently, preserving its length."""
    a, b = x[..., 0::2], x[..., 1::2]
    rotated_a = a * cos - b * sin
    rotated_b = a * sin + b * cos
    return torch.stack((rotated_a, rotated_b), dim=-1).flatten(-2).to(x.dtype)


def grouped_matmul(x, kv):
    """Multiply adjacent groups of query heads by their shared K or V matrix."""
    heads, tokens, dim = x.shape[-3:]
    kv_heads = kv.size(-3)
    if heads == kv_heads:
        return x @ kv
    # Fold the group into the rows of each matrix, keeping K/V compact.
    grouped = x.reshape(*x.shape[:-3], kv_heads, (heads // kv_heads) * tokens, dim)
    result = grouped @ kv
    return result.reshape(*x.shape[:-3], heads, tokens, kv.size(-1))


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention with scaled dot-product attention (SDPA) for full sequences."""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_kv_head = config.n_head if config.n_kv_head is None else config.n_kv_head
        if self.n_kv_head < 1 or self.n_head % self.n_kv_head:
            raise ValueError("n_kv_head must be a positive divisor of n_head")
        self.head_size = config.n_embd // self.n_head
        self.kv_size = self.n_kv_head * self.head_size
        self.c_attn = nn.Linear(config.n_embd, config.n_embd + 2 * self.kv_size)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # regularization
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                     .view(1, 1, config.block_size, config.block_size))

    def sdpa(self, q, k, v, **kwargs):
        # Match query heads for SDPA only. Cached K/V stay compact.
        group_size = self.n_head // self.n_kv_head
        if group_size > 1:
            k = k.repeat_interleave(group_size, dim=1)
            v = v.repeat_interleave(group_size, dim=1)
        return F.scaled_dot_product_attention(q, k, v, **kwargs)

    def paged_attention(self, q, cache, layer, past_len):
        # For a single prompt suffix, gathering K/V once lets SDPA process all new queries.
        if q.is_cuda and q.size(0) == 1:
            pages = cache.iter_pages(layer, 0)
            k, v = [torch.cat(blocks, dim=-2).unsqueeze(0) for blocks in zip(*pages)]
            # With ABC cached and DE as input, use rows D and E of the causal mask.
            end = past_len + q.size(-2)
            mask = self.bias[:, :, past_len:end, :end].bool()
            return self.sdpa(q, k, v, attn_mask=mask)

        # Each sequence has its own page table. Only the outputs need to be batched.
        outputs = []
        for sequence in range(q.size(0)):
            blocks = list(cache.iter_pages(layer, sequence))
            queries = q[sequence:sequence + 1]
            outputs.append(self.online_attention(queries, blocks, past_len))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    def online_attention(self, q, blocks, past_len, tile_size=128):
        """Accumulate softmax over K/V blocks in logical token order."""
        scale = 1.0 / math.sqrt(q.size(-1))
        outputs = []

        for i in range(0, q.size(-2), tile_size):
            queries = q[:, :, i:i + tile_size]
            start = past_len + i  # Absolute position of the first query in this block.
            stop = start + queries.size(-2)

            # Each query keeps two scalars and one weighted sum of value vectors.
            row_max = torch.full_like(queries[..., :1], -torch.inf)
            denominator = torch.zeros_like(row_max)
            numerator = torch.zeros_like(queries)

            # Key positions follow token order, independent of physical page IDs.
            j = 0
            for keys, values in blocks:
                if j >= stop:
                    break
                end = j + keys.size(-2)
                scores = grouped_matmul(queries, keys.transpose(-2, -1)) * scale
                # Only blocks that extend past the first query need a causal mask.
                if end - 1 > start:
                    mask = self.bias[:, :, start:stop, j:end]
                    scores = scores.masked_fill(mask == 0, -torch.inf)

                # If the maximum grows, rescale both running sums to the new maximum.
                new_max = torch.maximum(row_max, scores.amax(dim=-1, keepdim=True))
                rescale = torch.exp(row_max - new_max)
                weights = torch.exp(scores - new_max)
                # Apply dropout only to the numerator to match dropout(softmax(scores)) @ V.
                numerator = rescale * numerator + grouped_matmul(self.attn_dropout(weights), values)
                denominator = rescale * denominator + weights.sum(dim=-1, keepdim=True)
                row_max = new_max
                j = end

            outputs.append(numerator / denominator)

        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-2)

    def forward(self, x, cache=None, layer=None, rope=None):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        q, k, v = self.c_attn(x).split([C, self.kv_size, self.kv_size], dim=-1)
        q = q.view(B, T, self.n_head, self.head_size)
        k = k.view(B, T, self.n_kv_head, self.head_size)
        v = v.view(B, T, self.n_kv_head, self.head_size)
        if rope is not None:
            # Rotate only new queries and keys. Cached keys are already rotated.
            q = apply_rope(q, *rope)
            k = apply_rope(k, *rope)
            # Triton uses the same strides for K and V. Rotation copied K.
            v = v.contiguous()

        # (batch, heads, tokens, head size)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        paged_prefix_len = 0
        if isinstance(cache, PagedCache):
            paged_prefix_len = cache.lengths[layer]
            if not paged_prefix_len:
                # SDPA computes prefill attention. This kernel only stores the prompt.
                if k.is_cuda and k.dtype in (torch.float32, torch.bfloat16):
                    from mingpt.paged_decode import write_prompt
                    write_prompt(k, v, cache, layer)
                else:
                    cache.append(layer, k, v)
        elif cache is not None:
            k, v = cache.update(layer, k, v)

        if paged_prefix_len:
            if T == 1:
                if not q.is_cuda:
                    raise RuntimeError("Single-token paged decode requires CUDA and Triton")
                from mingpt.paged_decode import decode
                y = decode(q, k, v, cache, layer, paged_prefix_len)
            else:
                cache.append(layer, k, v)
                y = self.paged_attention(q, cache, layer, paged_prefix_len)
        elif T == k.size(-2):
            # Training and prefill already have all keys and values from the projection.
            y = self.sdpa(
                q, k, v, is_causal=True,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
            )
        else:
            # With a contiguous cache, one new query can see every key.
            scores = grouped_matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if T > 1:
                end = k.size(-2)
                scores = scores.masked_fill(self.bias[:, :, end-T:end, :end] == 0, -torch.inf)
            y = grouped_matmul(F.softmax(scores, dim=-1), v)

        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class Block(nn.Module):
    """ an unassuming Transformer block """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd),
            c_proj  = nn.Linear(4 * config.n_embd, config.n_embd),
            act     = NewGELU(),
            dropout = nn.Dropout(config.resid_pdrop),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x)))) # MLP forward

    def forward(self, x, cache=None, layer=None, rope=None):
        x = x + self.attn(self.ln_1(x), cache, layer, rope)
        x = x + self.mlpf(self.ln_2(x))
        return x

class GPT(nn.Module):
    """ GPT Language Model """

    @staticmethod
    def get_default_config():
        C = CN()
        # either model_type or (n_layer, n_head, n_embd) must be given in the config
        C.model_type = 'gpt'
        C.n_layer = None
        C.n_head = None
        C.n_kv_head = None  # Defaults to MHA. Use 1 for MQA or a divisor of n_head for GQA.
        C.n_embd =  None
        # these options must be filled in externally
        C.vocab_size = None
        C.block_size = None
        C.rope = False
        # dropout hyperparameters
        C.embd_pdrop = 0.1
        C.resid_pdrop = 0.1
        C.attn_pdrop = 0.1
        return C

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.block_size = config.block_size
        self.prefix_cache = None

        type_given = config.model_type is not None
        params_given = all([config.n_layer is not None, config.n_head is not None, config.n_embd is not None])
        assert type_given ^ params_given # exactly one of these (XOR)
        if type_given:
            # translate from model_type to detailed configuration
            config.merge_from_dict({
                # names follow the huggingface naming conventions
                # GPT-1
                'openai-gpt':   dict(n_layer=12, n_head=12, n_embd=768),  # 117M params
                # GPT-2 configs
                'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
                'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
                'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
                'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
                # Gophers
                'gopher-44m':   dict(n_layer=8, n_head=16, n_embd=512),
                # (there are a number more...)
                # I made these tiny models up
                'gpt-mini':     dict(n_layer=6, n_head=6, n_embd=192),
                'gpt-micro':    dict(n_layer=4, n_head=4, n_embd=128),
                'gpt-nano':     dict(n_layer=3, n_head=3, n_embd=48),
            }[config.model_type])

        self.head_size = config.n_embd // config.n_head
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = None if config.rope else nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.embd_pdrop),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # init all weights, and apply a special scaled init to the residual projections, per GPT-2 paper
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters (note we don't count the decoder parameters in lm_head)
        n_params = sum(p.numel() for p in self.transformer.parameters())
        print("number of parameters: %.2fM" % (n_params/1e6,))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    @classmethod
    def from_pretrained(cls, model_type):
        """
        Initialize a pretrained GPT model by copying over the weights
        from a huggingface/transformers checkpoint.
        """
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel

        # create a from-scratch initialized minGPT model
        config = cls.get_default_config()
        config.model_type = model_type
        config.vocab_size = 50257 # openai's model vocabulary
        config.block_size = 1024  # openai's model block_size
        model = GPT(config)
        sd = model.state_dict()

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        keys = [k for k in sd_hf if not k.endswith('attn.masked_bias')] # ignore these
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla nn.Linear.
        # this means that we have to transpose these weights when we import them
        assert len(keys) == len(sd)
        for k in keys:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, train_config):
        """
        This long function is unfortunately doing something very simple and is being very defensive:
        We are separating out all parameters of the model into two buckets: those that will experience
        weight decay for regularization and those that won't (biases, and layernorm/embedding weights).
        We are then returning the PyTorch optimizer object.
        """

        # separate out all parameters to those that will and won't experience regularizing weight decay
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, )
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = '%s.%s' % (mn, pn) if mn else pn # full param name
                # random note: because named_modules and named_parameters are recursive
                # we will see the same tensors p many many times. but doing it this way
                # allows us to know which parent module any tensor p belongs to...
                if pn.endswith('bias'):
                    # all biases will not be decayed
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    # weights of whitelist modules will be weight decayed
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    # weights of blacklist modules will NOT be weight decayed
                    no_decay.add(fpn)

        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params), )
        assert len(param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                    % (str(param_dict.keys() - union_params), )

        # create the pytorch optimizer object
        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": train_config.weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(optim_groups, lr=train_config.learning_rate, betas=train_config.betas)
        return optimizer

    def train(self, mode=True):
        if mode:
            self.prefix_cache = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self.prefix_cache = None
        return super().load_state_dict(*args, **kwargs)

    def forward(self, idx, targets=None, cache=None):
        """For incremental inference, pass only new tokens and a cache for this batch."""
        if cache is not None and (self.training or targets is not None):
            raise ValueError("KV caching requires eval mode without targets")
        past_len = len(cache) if cache is not None else 0
        seq_len = past_len + idx.size(1)
        if seq_len > self.block_size:
            raise ValueError(f"Context length {seq_len} exceeds block size {self.block_size}")
        # New tokens continue from the absolute positions already in the cache.
        pos = torch.arange(past_len, seq_len, device=idx.device)
        x = self.transformer.wte(idx)
        rope = None
        if self.transformer.wpe is None:
            rope = rope_angles(pos, self.head_size)  # Shared across all layers.
        else:
            x = x + self.transformer.wpe(pos)
        x = self.transformer.drop(x)
        for layer, block in enumerate(self.transformer.h):
            x = block(x, cache, layer, rope)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        # if we are given some desired targets also calculate the loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, do_sample=False, top_k=None, cache=None, reuse_prefix=False):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Call model.eval() before generating because KV caching requires evaluation mode.
        Pass an empty cache to override the default paged cache for this batch.
        With reuse_prefix=True, pass one complete prompt per call and keep weights fixed.
        Set model.prefix_cache = None to release the saved pages.
        """
        # The last prediction never goes back into the model.
        required = idx.size(1) + max_new_tokens - 1
        if required > self.block_size:
            raise ValueError(f"Generation needs {required} positions, block size is {self.block_size}")

        if max_new_tokens <= 0:
            return idx

        layers = len(self.transformer.h)
        idx_cond = idx
        if reuse_prefix:
            if idx.size(0) != 1 or cache is not None:
                raise ValueError("Prefix reuse requires one prompt and no external cache")
            if self.prefix_cache is None:
                self.prefix_cache = PrefixCache(layers)
            tokens = idx[0].tolist()
            cache = self.prefix_cache.lookup(tokens)
            # Prefill only the unmatched suffix. Keep the full prompt in the output.
            idx_cond = idx[:, len(cache):]
        elif cache is None:
            cache = PagedCache(PagePool(layers), idx.size(0))
        elif len(cache):
            raise ValueError("Generation requires an empty cache")

        for _ in range(max_new_tokens):
            logits, _ = self(idx_cond, cache=cache)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :].float() / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # either sample from the distribution or take the most likely element
            if do_sample:
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                _, idx_next = torch.topk(probs, k=1, dim=-1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)
            idx_cond = idx_next

        if reuse_prefix:
            self.prefix_cache.remember(tokens, cache)
        return idx
