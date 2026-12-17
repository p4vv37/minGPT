"""Compare static and paged generation under the same KV memory budget."""
import json
from statistics import median

import torch

from benchmarks.run import DATA, DEVICE, OUT, WARMUPS, clock, encode, make_model
from mingpt.cache import PagePool, PagedCache, StaticCache

KV_MIB = 288
PROMPT_LENGTHS = (384, 896)
REQUESTS_PER_LENGTH = 16
NEW_TOKENS = 128
REPEATS = 10


def make_prompts(vocab):
    text = DATA.read_text(encoding="utf-8")
    tokens = encode(text[len(text) * 9 // 10:], vocab)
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
    weights = model.transformer.wte.weight
    # Each position stores one key and one value per layer across all heads.
    bytes_per_token = 2 * layers * weights.size(1) * weights.element_size()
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


@torch.inference_mode()
def main():
    state = torch.load(OUT / "model.pt", map_location="cpu", weights_only=True)
    model = make_model(state["vocab"]).eval()
    model.load_state_dict(state["model"])
    groups = make_prompts(state["vocab"])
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
    (OUT / "batch.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
