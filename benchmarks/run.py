"""Train minGPT on character data and benchmark greedy generation."""
import json
import sys
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import torch

from mingpt.model import GPT
from mingpt.trainer import Trainer

CONTEXT, BATCH, SEED = 2048, 8, 42
STEPS, NEW_TOKENS = 2500, 512
WARMUPS, REPEATS, TTFT_REPEATS = 5, 20, 100
DATA = Path("projects/chargpt/input.txt")
KV_HEADS = 2  # 6 = MHA, 2 = GQA, 1 = MQA
OUT = Path(f"benchmark-results/bf16/kv-{KV_HEADS}")
INFERENCE_DTYPE = torch.bfloat16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HAMLET = """HAMLET:
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
"""


def make_model(vocab, dtype=torch.float32):
    cfg = GPT.get_default_config()
    cfg.model_type = None
    cfg.n_kv_head = KV_HEADS
    cfg.n_layer, cfg.n_head, cfg.n_embd = 6, 6, 384
    cfg.block_size, cfg.vocab_size = CONTEXT, len(vocab)
    cfg.embd_pdrop = cfg.resid_pdrop = cfg.attn_pdrop = 0.0
    return GPT(cfg).to(device=DEVICE, dtype=dtype)


def encode(text, vocab):
    ids = {char: i for i, char in enumerate(vocab)}
    return torch.tensor([ids[c] for c in text], device=DEVICE)


def clock():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


def train():
    text = DATA.read_text(encoding="utf-8")
    vocab = "".join(sorted(set(text)))
    tokens = encode(text, vocab)
    split = len(tokens) * 9 // 10
    training, held_out = tokens[:split], tokens[split:]
    if len(held_out) <= CONTEXT:
        raise ValueError(f"The validation split needs at least {CONTEXT + 1} characters")

    def batch(data, rng):
        windows = data.unfold(0, CONTEXT + 1, 1)
        starts = torch.randint(len(windows), (BATCH,), generator=rng)
        rows = windows[starts.to(DEVICE)]
        return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()

    rng = torch.Generator().manual_seed(SEED)
    validation = batch(held_out, torch.Generator().manual_seed(SEED))
    model = make_model(vocab)
    config = Trainer.get_default_config()
    optimizer = model.configure_optimizers(config)

    @torch.no_grad()
    def validate():
        model.eval()
        return model(*validation)[1].item()

    initial = validate()
    model.train()
    start = clock()
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        # Keep weights and optimizer state in FP32. Autocast only the forward pass.
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            loss = model(*batch(training, rng))[1]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)
        optimizer.step()
        if step == 1:
            first = loss.detach()
        if step % 250 == 0:
            print(f"Step {step}/{STEPS}, loss {loss.item():.4f}", flush=True)
    seconds = clock() - start
    final = validate()
    prompt = held_out[:CONTEXT - NEW_TOKENS].to("cpu", copy=True)
    torch.save(dict(model=model.state_dict(), vocab=vocab, prompt=prompt), OUT / "model.pt")
    return dict(steps=STEPS, batch_size=BATCH, seconds=seconds,
                tokens_per_second=STEPS * BATCH * CONTEXT / seconds,
                train_loss=[first.item(), loss.item()], validation_loss=[initial, final])


def token_times(model, prompt):
    # Each forward starts one token. Keep this hook out of throughput measurements.
    marks = []

    cache = None

    def mark(module=None, args=None, kwargs=None):
        nonlocal cache
        # Keep a reference to measure the cache without changing generate()'s return value.
        if kwargs is not None:
            cache = kwargs["cache"]
        if prompt.is_cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            marks.append(event)
        else:
            marks.append(perf_counter())

    with model.register_forward_pre_hook(mark, with_kwargs=True):
        model.generate(prompt, NEW_TOKENS)
        mark()  # Record the end time of the last generated token.
    if prompt.is_cuda:
        torch.cuda.synchronize()
        times = [a.elapsed_time(b) for a, b in zip(marks, marks[1:])]
    else:
        times = [(b - a) * 1000 for a, b in zip(marks, marks[1:])]
    kv_bytes = sum(page.nbytes for page in cache.pool.pages)
    return times, kv_bytes


def write_sample(model, vocab, fallback):
    # Sampling is separate from the timed greedy runs.
    prompt = HAMLET if set(HAMLET) <= set(vocab) else "".join(vocab[i] for i in fallback)
    torch.manual_seed(SEED)
    output = model.generate(encode(prompt, vocab)[None], NEW_TOKENS, temperature=0.8, do_sample=True)
    text = "".join(vocab[i] for i in output[0, len(prompt):].tolist())
    (OUT / "sample.txt").write_text(text, encoding="utf-8")
    print(prompt + text)
    return prompt


@torch.inference_mode()
def generate():
    state = torch.load(OUT / "model.pt", map_location="cpu", weights_only=True)
    vocab = state["vocab"]
    model = make_model(vocab, INFERENCE_DTYPE).eval()
    model.load_state_dict(state["model"])
    prompt = state["prompt"].to(DEVICE)[None]

    def measure(length, repeats):
        times = []
        for _ in range(WARMUPS + repeats):
            start = clock()
            model.generate(prompt, length)
            times.append((clock() - start) * 1000)
        return times[WARMUPS:]

    # Generating one token includes the prompt pass and greedy selection.
    durations = measure(NEW_TOKENS, REPEATS)
    first = measure(1, TTFT_REPEATS)
    total, ttft = median(durations), median(first)

    times, kv_bytes = token_times(model, prompt)
    sample = write_sample(model, vocab, state["prompt"])
    return dict(dtype=str(INFERENCE_DTYPE), prompt_tokens=prompt.size(1), new_tokens=NEW_TOKENS, duration_ms=durations,
                median_ms=total, p95_ms=quantiles(durations, n=20, method="inclusive")[-1],
                ttft_ms=ttft, first_token_ms=first, decode_ms=(total - ttft) / (NEW_TOKENS - 1),
                tokens_per_second=NEW_TOKENS * 1000 / total, token_ms=times,
                sample_prompt=sample, kv_bytes=kv_bytes)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("--train", "--generate"):
        sys.exit("Usage: python -m benchmarks.run --train | --generate")
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    name = sys.argv[1][2:]
    result = train() if name == "train" else generate()
    result.update(seed=SEED, context=CONTEXT, device=DEVICE, torch=torch.__version__)
    if DEVICE == "cuda":
        result.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                      peak_bytes=torch.cuda.max_memory_allocated(),
                      reserved_bytes=torch.cuda.max_memory_reserved())
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)
