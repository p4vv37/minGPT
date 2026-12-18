"""Compare batched generation and prefix reuse across sequential requests."""
import json
import sys
from statistics import median

import torch

from benchmarks.run import DATA, DEVICE, INFERENCE_DTYPE, OUT, WARMUPS, clock, encode, make_model
from mingpt.cache import PagePool, PagedCache, StaticCache

KV_MIB = 288
PROMPT_LENGTHS = (384, 896)
REQUESTS_PER_LENGTH = 16
NEW_TOKENS = 128
REPEATS = 10


def validation_tokens(vocab):
    text = DATA.read_text(encoding="utf-8")
    return encode(text[len(text) * 9 // 10:], vocab)


def make_prompts(vocab):
    tokens = validation_tokens(vocab)
    # Only the input data shares a prefix. Both caches receive complete prompts.
    prefix, tokens = tokens[:256], tokens[256:]
    groups = []
    for length in PROMPT_LENGTHS:
        count = REQUESTS_PER_LENGTH * (length - len(prefix))
        suffixes = tokens[:count].view(REQUESTS_PER_LENGTH, -1)
        groups.append(torch.cat((prefix.expand(REQUESTS_PER_LENGTH, -1), suffixes), dim=1))
        tokens = tokens[count:]
    return groups


def run_queue(model, groups, paged):
    layers = len(model.transformer.h)
    attn = model.transformer.h[0].attn
    # Each position stores one key and one value per layer across all KV heads.
    bytes_per_token = 2 * layers * attn.kv_size * attn.c_attn.weight.element_size()
    budget = KV_MIB * 1024**2 // bytes_per_token
    pool = PagePool(layers) if paged else None

    batches = []
    for prompts in groups:
        slots = model.block_size
        if paged:
            # The final prediction never enters the cache. Reserve whole pages.
            required = prompts.size(1) + NEW_TOKENS - 1
            pages = (required + pool.page_size - 1) // pool.page_size
            slots = pages * pool.page_size

        batch_size = budget // slots
        if batch_size == 0:
            raise ValueError("KV budget cannot fit one request")
        for batch in prompts.split(batch_size):
            cache = PagedCache(pool, len(batch)) if paged else StaticCache(layers, slots)
            model.generate(batch, NEW_TOKENS, cache=cache)
            batches.append(len(batch))
            if paged:
                cache.free()
            del cache
    return batches


def run_sequential(model, prompts, count, reuse):
    model.prefix_cache = None
    outputs, times = [], []
    processed = 0
    start = clock()
    for prompt in prompts.split(1):
        output = model.generate(prompt, count, reuse_prefix=reuse)
        if count == 1:
            times.append(clock())
        processed += prompt.size(1) - (model.prefix_cache.reused if reuse else 0)
        outputs.append(output[:, -count:])
    seconds = clock() - start
    model.prefix_cache = None
    ttft = [(end - begin) * 1000 for begin, end in zip([start] + times, times)]
    return torch.cat(outputs), processed, ttft, seconds


def prefix_benchmark(model, vocab):
    # Only the input builder knows where the shared text ends.
    requests, shared, ending = 32, 1536, 128
    tokens = validation_tokens(vocab)
    suffixes = tokens[shared:shared + requests * ending].view(requests, ending)
    prompts = torch.cat((tokens[:shared].expand(requests, -1), suffixes), dim=1)
    result = dict(requests=requests, shared_tokens=shared, suffix_tokens=ending,
                  new_tokens=NEW_TOKENS, device=DEVICE)

    # Measure first tokens separately so timing them doesn't interrupt full generation.
    for count in (1, NEW_TOKENS):
        for i in range(WARMUPS + REPEATS):
            outputs = []
            for reuse in ((False, True) if i % 2 == 0 else (True, False)):
                output, processed, ttft, seconds = run_sequential(model, prompts, count, reuse)
                outputs.append(output)
                if i < WARMUPS:
                    continue
                name = "on" if reuse else "off"
                stats = result.setdefault(name, dict(first_ms=[], later_ms=[], seconds=[]))
                if count == 1:
                    stats["prefill_tokens"] = processed
                    stats["first_ms"].append(ttft[0])
                    stats["later_ms"].extend(ttft[1:])
                else:
                    stats["seconds"].append(seconds)
            # BF16 rounding can change a greedy choice and every token that follows.
            if INFERENCE_DTYPE == torch.float32 and not torch.equal(*outputs):
                raise ValueError("Prefix reuse changed the generated tokens")

    identical = (outputs[0] == outputs[1]).all(dim=1).sum().item()
    result["identical_continuations"] = identical
    print(f"Identical greedy continuations with and without reuse: {identical}/{requests}")
    for name in ("off", "on"):
        stats = result[name]
        seconds = median(stats["seconds"])
        stats.update(median_s=seconds, tokens_per_second=requests * NEW_TOKENS / seconds)
        print(f"Reuse {name}: {stats['prefill_tokens']:,} prefill tokens, "
              f"TTFT {median(stats['first_ms']):.3f} ms first, {median(stats['later_ms']):.3f} ms later, "
              f"{seconds:.3f} s, {stats['tokens_per_second']:,.2f} tokens/s")
    return result


def batch_benchmark(model, vocab):
    groups = make_prompts(vocab)
    tokens = sum(len(group) for group in groups) * NEW_TOKENS

    times = {"static": [], "paged": []}
    sizes = {}
    for i in range(WARMUPS + REPEATS):
        # Alternate which implementation runs first.
        for name in (times if i % 2 == 0 else reversed(times)):
            start = clock()
            sizes[name] = run_queue(model, groups, paged=name == "paged")
            elapsed = clock() - start
            if i >= WARMUPS:
                times[name].append(elapsed)

    result = dict(kv_mib=KV_MIB, prompt_lengths=PROMPT_LENGTHS, new_tokens=NEW_TOKENS,
                  requests_per_length=REQUESTS_PER_LENGTH, device=DEVICE)
    for name, durations in times.items():
        seconds = median(durations)
        result[name] = dict(batch_sizes=sizes[name], seconds=durations,
                            median_s=seconds, tokens_per_second=tokens / seconds)
        print(f"{name}: {sizes[name]}, {seconds:.3f} s, {tokens / seconds:,.2f} tokens/s")
    return result


@torch.inference_mode()
def main():
    if sys.argv[1:] not in ([], ["--prefix"]):
        sys.exit("Usage: python -m benchmarks.batch [--prefix]")
    state = torch.load(OUT / "model.pt", map_location="cpu", weights_only=True)
    model = make_model(state["vocab"], INFERENCE_DTYPE).eval()
    model.load_state_dict(state["model"])
    if sys.argv[1:]:
        name, result = "prefix", prefix_benchmark(model, state["vocab"])
    else:
        name, result = "batch", batch_benchmark(model, state["vocab"])
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
