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

from mingpt.utils import CfgNode as CN, DynamicCache, StaticCache, PagedCache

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
    angles = positions[:, None] * frequencies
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


def flash_attention(q, k, v, tile_size, dropout, window=0):
    """Educational causal FlashAttention forward. Shapes: (batch, heads, tokens, head_size)."""
    # split returns views. Paged attention supplies the same pairs from physical pages.
    blocks = list(zip(k.split(tile_size, dim=-2), v.split(tile_size, dim=-2)))
    return online_attention(q, blocks, k.size(-2), tile_size, dropout, window)


def paged_attention(q, k, v, cache, layer, tile_size, dropout, window=0):
    """Each sequence has its own page table. Stack only the final outputs."""
    outputs = []
    for seq in range(q.size(0)):
        cache.append(seq, layer, k[seq], v[seq])
        blocks = list(cache.iter_pages(seq, layer))
        length = cache.lengths[seq][layer]
        outputs.append(online_attention(q[seq], blocks, length, tile_size, dropout, window))
    return torch.stack(outputs)


def online_attention(q, blocks, length, tile_size, dropout, window=0):
    """Stream K/V blocks in logical order for each tile of queries."""
    past = length - q.size(-2)
    scale = 1 / math.sqrt(q.size(-1))
    positions = torch.arange(length, device=q.device)
    outputs = []

    for i in range(0, q.size(-2), tile_size):
        queries = q[..., i:i + tile_size, :]
        start = past + i  # absolute position of the first query
        stop = start + queries.size(-2)
        rows = positions[start:stop, None]

        # Each query keeps one maximum, one denominator and one vector numerator.
        row_max = torch.full_like(queries[..., :1], -torch.inf)
        denominator = torch.zeros_like(row_max)
        numerator = torch.zeros_like(queries)

        # Skip entire KV blocks outside the union of these queries' windows.
        first = max(0, start - window + 1) if window else 0
        block_size = blocks[0][0].size(-2)  # only the last block can be shorter
        for block in range(first // block_size, (stop - 1) // block_size + 1):
            keys, values = blocks[block]
            j = block * block_size
            cols = positions[j:j + keys.size(-2)]
            scores = grouped_matmul(queries, keys.transpose(-2, -1)) * scale
            scores = scores.masked_fill(cols > rows, -torch.inf)
            if window:
                scores = scores.masked_fill(cols <= rows - window, -torch.inf)

            # Online softmax: express old and new terms relative to the same maximum.
            new_max = torch.maximum(row_max, scores.amax(dim=-1, keepdim=True))
            if window:
                # A later query may see no keys yet. Avoid exp(-inf - -inf).
                new_max = new_max.clamp_min(torch.finfo(scores.dtype).min)
            rescale = torch.exp(row_max - new_max)
            weights = torch.exp(scores - new_max)

            denominator = rescale * denominator + weights.sum(dim=-1, keepdim=True)
            numerator = rescale * numerator + grouped_matmul(dropout(weights), values)
            row_max = new_max

        outputs.append(numerator / denominator)

    return torch.cat(outputs, dim=-2)


class CausalSelfAttention(nn.Module):
    """
    A vanilla multi-head masked self-attention layer with a projection at the end.
    It is possible to use torch.nn.MultiheadAttention here but I am including an
    explicit implementation here to show that there is nothing too scary here.
    """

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
        self.window = config.window_size
        if self.window < 0:
            raise ValueError("window_size must be non-negative")
        # A local window always uses the blockwise path.
        self.flash_tile_size = config.flash_tile_size or self.window

    def forward(self, x, cache=None, layer_idx=None, rope=None):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        q, k, v = self.c_attn(x).split([C, self.kv_size, self.kv_size], dim=-1)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_size).transpose(1, 2)

        # Rotate only new queries and keys. Cached keys are already rotated.
        if rope is not None:
            q = apply_rope(q, *rope)
            k = apply_rope(k, *rope)

        if isinstance(cache, PagedCache) and self.flash_tile_size:
            y = paged_attention(q, k, v, cache, layer_idx, self.flash_tile_size, self.attn_dropout, self.window)
        else:
            # Only new tokens need queries. Keys and values cover the full prefix.
            if cache is not None:
                k, v = cache.update(layer_idx, k, v)

            end = k.size(-2)
            if self.flash_tile_size:
                y = flash_attention(q, k, v, self.flash_tile_size, self.attn_dropout, self.window)
            else:
                att = grouped_matmul(q, k.transpose(-2, -1)) / math.sqrt(k.size(-1))
                if T > 1:
                    # New queries correspond to the last T rows of the causal mask.
                    att = att.masked_fill(self.bias[:, :, end-T:end, :end] == 0, float('-inf'))
                att = F.softmax(att, dim=-1)
                att = self.attn_dropout(att)
                y = grouped_matmul(att, v) # (B, nh, T_new, T_full) x (B, nh, T_full, hs) -> (B, nh, T_new, hs)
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

    def forward(self, x, cache=None, layer_idx=None, rope=None):
        x = x + self.attn(self.ln_1(x), cache, layer_idx, rope)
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
        C.n_kv_head = None  # None = MHA, 1 = MQA, other divisors = GQA
        C.n_embd =  None
        # these options must be filled in externally
        C.vocab_size = None
        C.block_size = None
        C.rope = False
        C.static_cache = True
        C.prefix_cache = False
        C.page_size = 0  # positive values select PagedCache
        C.window_size = 0  # 0 = full context, otherwise includes the current token
        C.flash_tile_size = 0  # positive values select the educational implementation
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
        self.static_cache = config.static_cache
        self.page_size = config.page_size
        self.prefix_cache = config.prefix_cache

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

        self.reset_cache()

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
        if mode and self.prefix_cache:
            self.reset_cache()  # K/V become stale when training changes the weights
        return super().train(mode)

    def reset_cache(self):
        layers = len(self.transformer.h)
        if self.page_size:
            self._cache = PagedCache(layers, self.page_size)
        elif self.static_cache:
            self._cache = StaticCache(layers, self.block_size)
        else:
            self._cache = DynamicCache(layers)

    def forward(self, idx, targets=None, use_cache=False):
        """With use_cache=True, pass only new tokens and call reset_cache() between sequences."""
        cache = self._cache if use_cache else None
        start = len(cache) if cache is not None else 0
        end = start + idx.size(1)
        if end > self.block_size:
            raise ValueError(f"Context length {end} exceeds block size {self.block_size}")
        pos = torch.arange(start, end, device=idx.device)
        x = self.transformer.wte(idx)
        rope = None
        if self.transformer.wpe is None:
            rope = rope_angles(pos, self.head_size)  # shared across all layers
        else:
            x = x + self.transformer.wpe(pos)
        x = self.transformer.drop(x)
        for i, block in enumerate(self.transformer.h):
            x = block(x, cache, i, rope)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        # if we are given some desired targets also calculate the loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, do_sample=False, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.

        Prefill the cache with the prompt, then decode one token at a time.
        """
        # Prefix reuse is opt-in for single requests with fixed model weights.
        reuse = self.prefix_cache and self.page_size and not self.training and idx.size(0) == 1
        if not reuse or len(self._cache):
            self.reset_cache()
        tokens = idx[:, -self.block_size:]
        if reuse and max_new_tokens > 0:
            prompt = tokens[0].tolist()
            skipped = self._cache.reuse_prefix(0, prompt)
            tokens = tokens[:, skipped:]

        for step in range(max_new_tokens):
            logits, _ = self(tokens, use_cache=True)
            if reuse and step == 0:
                self._cache.remember_prefix(0, prompt)
            logits = logits[:, -1, :] / temperature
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

            idx = torch.cat((idx, idx_next), dim=1)

            tokens = idx_next
            if len(self._cache) == self.block_size:
                # Sliding the window changes absolute positions.
                if reuse:
                    self._cache.free(0)
                else:
                    self.reset_cache()
                tokens = idx[:, -self.block_size:]

        if reuse:
            if 0 in self._cache.page_table:
                self._cache.free(0)
        else:
            self.reset_cache()
        return idx
