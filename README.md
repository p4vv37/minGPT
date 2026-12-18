# minGPT - Beyond the Basics

Starting with [Andrej Karpathy's original minGPT](https://github.com/karpathy/minGPT), this repository explores several techniques used in modern language models. Each technique is introduced through a small, runnable change to the same codebase.

Follow the [commit history](https://github.com/p4vv37/minGPT-beyond-the-basics/commits/main/) to see how each step builds on the previous one. To study a single technique, select **Show the changes** under its heading to see just that commit’s diff. **Show the code** opens the full project at that step.

## Learning timeline

| Step | Technique | What changes | Commit | Diff |
| --- | --- | --- | --- | --- |
| 00 | [Baseline](#step-00---baseline) | Measure training and generation on Tiny Shakespeare | [`b33be9e`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/b33be9e7af0b39ddf4421826e1d2a508238cf158) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/63a5b4991565e867bd4ad8f8407e3056d1e9916f...b33be9e7af0b39ddf4421826e1d2a508238cf158) |
| 01 | [Dynamic KV cache](#step-01---dynamic-kv-cache) | Reuse keys and values during generation | [`af19a7c`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/af19a7c36da679e15e1a89635de26ff214eefd8f) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/b33be9e7af0b39ddf4421826e1d2a508238cf158...af19a7c36da679e15e1a89635de26ff214eefd8f) |
| 02a | [Tiled attention](#step-02a---tiled-attention-with-online-softmax) | Compute softmax across blocks of keys | [`cd78e59`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/cd78e59885260125cba9d672e544fbb4ec73b41c) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/af19a7c36da679e15e1a89635de26ff214eefd8f...cd78e59885260125cba9d672e544fbb4ec73b41c) |
| 02b | [PyTorch SDPA](#step-02b---pytorch-sdpa) | Use SDPA for training and prefill, keep direct attention for decode | [`82544d5`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/82544d5a1ff958389b63cf1fb5f208a6d18c7784) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/cd78e59885260125cba9d672e544fbb4ec73b41c...82544d5a1ff958389b63cf1fb5f208a6d18c7784) |
| 03 | [Static KV cache](#step-03---static-kv-cache) | Write new keys and values into fixed buffers | [`c88d597`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/c88d59768289a35d61727dd52a2d2ed4d2c2c437) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/82544d5a1ff958389b63cf1fb5f208a6d18c7784...c88d59768289a35d61727dd52a2d2ed4d2c2c437) |
| 04a | [Paged KV cache](#step-04a---paged-kv-cache) | Allocate pages as sequences grow | [`31c9994`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/31c9994b9f1498bb0737913b793cda43870af85f) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/c88d59768289a35d61727dd52a2d2ed4d2c2c437...31c9994b9f1498bb0737913b793cda43870af85f) |
| 04b | [Batch benchmark](#step-04b---batch-benchmark) | Compare static and paged caches under a fixed KV budget | [`5dc0d9b`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/5dc0d9b65efad3c7a22f42c7bce93a9576912978) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/31c9994b9f1498bb0737913b793cda43870af85f...5dc0d9b65efad3c7a22f42c7bce93a9576912978) |
| 05a | [PagedAttention in PyTorch](#step-05a---pagedattention-in-pytorch) | Read keys and values directly from pages | [`ac7e788`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/5dc0d9b65efad3c7a22f42c7bce93a9576912978...ac7e78873ad6ed7631b5cc86c7784fde0a5aef73) |
| 05b | [PagedAttention in Triton](#step-05b---pagedattention-in-triton-example-of-kernel-fusion) | Write prompt K/V in parallel and fuse KV writes with attention during decode | [`46a033a`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/46a033a74131ba6cee9a715e652be701a89b73ab) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73...46a033a74131ba6cee9a715e652be701a89b73ab) |
| 06 | [Prefix caching](#step-06---prefix-caching) | Reuse full KV pages across requests with a common prompt prefix | [`6f20b24`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/46a033a74131ba6cee9a715e652be701a89b73ab...6f20b244d21698c0a474f4ff7fdd49653c7e0d2a) |
| 07 | [Rotary position embeddings](#step-07---rotary-position-embeddings) | Rotate queries and keys to encode relative positions | [`ea24cbc`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/ea24cbc71dc312b41430b0ee296c0b5b372b1893) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a...ea24cbc71dc312b41430b0ee296c0b5b372b1893) |
| 08 | [MQA and GQA](#step-08---mqa-and-gqa) | Share keys and values across query heads | [`8d339d1`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/8d339d1dffd7614e858f2fb640ccd90fbad25495) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/ea24cbc71dc312b41430b0ee296c0b5b372b1893...8d339d1dffd7614e858f2fb640ccd90fbad25495) |
| 09 | [BF16](#step-09---bf16) | Train with mixed precision and halve KV storage | [`ec8231b`](https://github.com/p4vv37/minGPT-beyond-the-basics/commit/ec8231b0c7f7ee466160367a993cf7ba0fa17a95) | [View changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/8d339d1dffd7614e858f2fb640ccd90fbad25495...ec8231b0c7f7ee466160367a993cf7ba0fa17a95) |

[Training results](#training) · [Generation results](#greedy-generation) · [Batch results](#batch-results) · [Prefix reuse](#32-sequential-requests-with-a-shared-prefix)

## Step 09 - BF16

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/ec8231b0c7f7ee466160367a993cf7ba0fa17a95) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/8d339d1dffd7614e858f2fb640ccd90fbad25495...ec8231b0c7f7ee466160367a993cf7ba0fa17a95)

**Do we need four bytes?** [Bfloat16](https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus)
keeps the eight exponent bits of FP32 and cuts the fraction from 23 bits
to 7. That preserves roughly the same range but rounds nearby numbers
to the same value.

During [training](benchmarks/run.py#L81), PyTorch [autocast](https://docs.pytorch.org/docs/2.9/amp.html)
runs matrix multiplications in BF16 while weights and optimizer state
stay in FP32. During generation, both weights and KV pages use BF16.
The [Triton kernel](mingpt/paged_decode.py#L30) converts values to FP32
before accumulating dot products and softmax sums.

**Did FlashAttention finally run?** Yes. On the same GQA checkpoint,
the profiler showed memory-efficient SDPA for FP32 prefill and FlashAttention
for BF16. [Time to first token](#greedy-generation) fell from **3.197 to 1.089 ms**.
The next 511 tokens still use the Triton kernel, so overall throughput
rose by only **4.6%**. The KV cache shrank from **12 to 6 MiB**.

## Step 08 - MQA and GQA

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/8d339d1dffd7614e858f2fb640ccd90fbad25495) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/ea24cbc71dc312b41430b0ee296c0b5b372b1893...8d339d1dffd7614e858f2fb640ccd90fbad25495)

**Do all six query heads need their own keys and values?** Multi-head
attention (MHA) gives each head its own K/V pair. [Multi-query attention
(MQA)](https://arxiv.org/abs/1911.02150) shares one pair across all heads.
[Grouped-query attention (GQA)](https://arxiv.org/abs/2305.13245) shares
one pair per group.

| Variant | Q0 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | --- | --- | --- | --- | --- | --- |
| MHA | KV0 | KV1 | KV2 | KV3 | KV4 | KV5 |
| GQA | KV0 | KV0 | KV0 | KV1 | KV1 | KV1 |
| MQA | KV0 | KV0 | KV0 | KV0 | KV0 | KV0 |

In GQA, Q0, Q1 and Q2 all use KV head 0. Each query computes its
own softmax, so the three heads can give different weights to the same values.
The [decode kernel](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/8d339d1dffd7614e858f2fb640ccd90fbad25495/mingpt/paged_decode.py#L13) finds the shared head with
`kv_head = query_head // group_size`. Only the first head in each group
writes the new K/V pair to the cache.

All three models use learned absolute positions as in step 06 and the same
seed for [2,500 training steps](#training).

| Metric | MHA | GQA | MQA |
| --- | ---: | ---: | ---: |
| Query heads | 6 | 6 | 6 |
| KV heads | 6 | 2 | 1 |
| Parameters | 11.48M | 10.30M | **10.01M** |
| KV cache per request | 36 MiB | 12 MiB | **6 MiB** |
| TTFT | 3.260 ms | 3.286 ms | **3.156 ms** |
| TPOT | 0.775 ms | 0.788 ms | **0.751 ms** |
| Tokens/s | 1,282 | 1,262 | **1,323** |
| Validation loss (full split) | 1.564 | **1.546** | 1.550 |

**What gets cheaper?** With 2,048 slots, each KV head costs
`2 × 6 layers × 2,048 slots × 64 channels × 4 bytes = 6 MiB` across the model.
Under the [288 MiB budget](#step-04b---batch-benchmark), a static cache fits
8 requests with MHA, 24 with GQA or 48 with MQA.

MQA cuts the cache from 36 to 6 MiB per request. [Throughput](#greedy-generation)
rose by just 3% in this run. All six queries still read their keys and values
and compute separate attention scores. During training and prefill,
[FP32 SDPA](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/8d339d1dffd7614e858f2fb640ccd90fbad25495/mingpt/model.py#L82) also gets temporary copies of the shared heads.

## Step 07 - Rotary position embeddings

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/ea24cbc71dc312b41430b0ee296c0b5b372b1893) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a...ea24cbc71dc312b41430b0ee296c0b5b372b1893)

Rotary position embeddings (RoPE) [rotate queries and keys](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ea24cbc71dc312b41430b0ee296c0b5b372b1893/mingpt/model.py#L133)
in pairs of coordinates. Each pair has its own [rotation frequency](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ea24cbc71dc312b41430b0ee296c0b5b372b1893/mingpt/model.py#L30)
$\theta$. At position $p$, the pair rotates by $p\theta$.

For one pair, [`apply_rope`](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ea24cbc71dc312b41430b0ee296c0b5b372b1893/mingpt/model.py#L40) is a 2D rotation.

```python
def rotate(a, b, angle):
    return (a * cos(angle) - b * sin(angle),
            a * sin(angle) + b * cos(angle))
```

**What changes in the attention score?** Imagine that one pair in both
the query and the key starts at `(1, 0)`. For easy arithmetic, use a
rotation of 20° per position. The dot product of these two unit vectors
is the cosine of the angle between them.

| Query position | Key position | Angle between them | Dot product |
| --- | --- | --- | --- |
| 5 → 100° | 2 → 40° | 60° | 0.5 |
| 6 → 120° | 3 → 60° | 60° | 0.5 |
| 6 → 120° | 6 → 120° | 0° | 1.0 |

Moving both positions forward by one rotates both vectors equally, so
their dot product stays the same. Attention sums these contributions
across all pairs. The model rotates each key once before caching it
and leaves values unchanged.

**RoPE learned faster and overfit earlier** on Tiny Shakespeare. Validation
loss on the full split fell below 1.60 after 775 steps with RoPE and 1,925
with learned positions. RoPE reached its lowest loss at **step 1,250**, halfway
through the [training budget](#training).

This implementation computes rotations on every forward pass.
[Decode time per token](#greedy-generation) rose from 0.783 to 1.220 ms.

[RoFormer, Eq. 16](https://arxiv.org/pdf/2104.09864#page=5) · [Benchmark settings](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ea24cbc71dc312b41430b0ee296c0b5b372b1893/benchmarks/run.py#L26)

## Step 06 - Prefix caching

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/46a033a74131ba6cee9a715e652be701a89b73ab...6f20b244d21698c0a474f4ff7fdd49653c7e0d2a)

**What if two requests start with the same text?** In causal attention,
adding a different ending cannot change the keys and values of earlier
tokens. A second request can reuse them and run prefill only on the new ending.

Imagine two tokens per page. After processing `A B C D E`, the cache keeps
`[A B]` and `[C D]`. For `A B C D F`, only `F` needs a forward pass.
For `X B C D F`, even `[C D]` needs recomputing because its context changed.

The [lookup](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a/mingpt/cache.py#L147) identifies each page by its token IDs and
the previous page's ID. It stops at the first mismatch. Only [complete prompt
pages](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a/mingpt/cache.py#L163) are retained. Even an identical prompt needs at
least one input token to compute logits, so a prompt ending exactly on a
page boundary recomputes its last page.

### 32 sequential requests with a shared prefix

Imagine asking 32 different questions about the same document. The
[benchmark](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a/benchmarks/batch.py#L83) sends one request at a time. Each
prompt starts with the same 1,536 tokens and ends with 128 different tokens.
Each response adds 128 generated tokens.

```bash
python -m benchmarks.batch --prefix
```

| Metric | Reuse off | Reuse on |
| --- | ---: | ---: |
| Prefill tokens processed | 53,248 | **5,632** |
| TTFT, first request | 3.714 ms | 3.712 ms |
| TTFT, requests 2-32 | 3.721 ms | **2.267 ms** |
| Time for all 32 requests | 3.368 s | 3.337 s |
| Output tokens/s | 1,216.15 | 1,227.35 |

The first token arrived **39.1% sooner** on subsequent requests. Total
time fell by just **0.9%** in this run. Both paths generated the same
4,096 tokens.

The first request starts with an empty cache. Each of the next 31 requests
reuses 12 pages and processes only its own ending. That cuts prefill from
32 × 1,664 to 1,664 + 31 × 128 tokens, **89.4% fewer**.

[SDPA](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a/mingpt/model.py#L49) still reads the cached keys and values to compute
attention for the new queries. Each request also needs 127 decode steps
after its first output token. Those steps account for most of the total time.

Pass one full prompt at a time to [generate](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a/mingpt/model.py#L414).

```python
model.eval()
first = model.generate(prompt_a, 128, reuse_prefix=True)
second = model.generate(prompt_b, 128, reuse_prefix=True)
model.prefix_cache = None  # Release the retained pages.
```

See [vLLM's automatic prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/)
for a similar way to identify blocks and manage their lifetime.

## Step 05b - PagedAttention in Triton (Example of kernel fusion)

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/46a033a74131ba6cee9a715e652be701a89b73ab) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73...46a033a74131ba6cee9a715e652be701a89b73ab)

**What is Triton?** [Triton](https://triton-lang.org/main/index.html) is a
language and compiler for writing GPU kernels in Python. A kernel is a function
that runs in parallel on the GPU.

Step 05b uses two kernels. Both follow the same [page table](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/46a033a74131ba6cee9a715e652be701a89b73ab/mingpt/paged_decode.py#L75)
to find each request's K/V in GPU memory.

- **Prefill.** The [prompt kernel](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/46a033a74131ba6cee9a715e652be701a89b73ab/mingpt/paged_decode.py#L48) copies each
  token's keys and values into its page. One Triton program handles one
  token across all heads. SDPA still computes attention.
- **Decode.** The [decode kernel](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/46a033a74131ba6cee9a715e652be701a89b73ab/mingpt/paged_decode.py#L7) writes the new
  key and value, computes scores and accumulates the weighted sum of values.
  One Triton program handles one head of one request. Combining these
  operations in a single kernel is called **kernel fusion**.

**Why does decode start with the newest token?** Its key and value are
already in registers, so the kernel can use them immediately. The math is
the [same online softmax as in step 02a](#step-02a---tiled-attention-with-online-softmax).
With just one score $s$, the running maximum is $s$ and the weight is
$e^{s-s}=1$. That explains why the [initial denominator is 1 and the numerator
is the new value vector](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/46a033a74131ba6cee9a715e652be701a89b73ab/mingpt/paged_decode.py#L26). Each older page then
updates those same running sums.

### How does the prompt kernel affect TTFT?

During prefill, a 1,536-token prompt fills 12 pages. [Writing K and V
separately](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/46a033a74131ba6cee9a715e652be701a89b73ab/mingpt/cache.py#L124) for each page across six layers takes
144 tensor writes. The Triton kernel copies the same data in **six kernel
launches**, one per layer.

| KV write implementation | Time to first token (TTFT) |
| --- | ---: |
| PyTorch | 3.530 ms |
| Triton | **3.199 ms** |

The benchmark alternated between implementations for 100 runs each.
Both used SDPA for attention. Writing K/V in parallel reduced median TTFT
by **9.4%**.

### Batch results

The [benchmark](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/46a033a74131ba6cee9a715e652be701a89b73ab/benchmarks/batch.py#L31) uses the same 32 requests and
288 MiB KV budget at each step. Each row reports the measurement from
that step.

| Step | Cache and implementation | Batches × requests | Time for 32 requests | Output tokens/s |
| --- | --- | ---: | ---: | ---: |
| 04b | Paged, gather before attention | 2 × 16 | 885.62 ms | 4,625.00 |
| 05a | Paged, PyTorch page loop | 2 × 16 | 9,443.66 ms | 433.73 |
| 05b | Static, PyTorch | 4 × 8 | 458.37 ms | 8,936.05 |
| 05b | Paged, Triton | 2 × 16 | **238.11 ms** | **17,202.20** |

In step 05b, both caches produced the same 4,096 tokens. The paged cache
delivered **1.93× the throughput** of the static cache. Most of that gain
came from fitting twice as many requests in a batch. In a separate run
with both paths limited to batches of eight, Triton took 423.77 ms and
static took 455.50 ms, a **7.0%** reduction.

**How much does fusing the decode write help?** Before adding the prompt kernel,
Python wrote each request’s K/V into its page and Triton computed attention.
The 32 requests took 569.09 ms. Combining both operations in the kernel
brought that down to **237.91 ms**. Both variants used batches of 16.
The timings include page allocation and address table updates. Warm-up
runs cover the initial kernel compilation.

## Step 05a - PagedAttention in PyTorch

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/5dc0d9b65efad3c7a22f42c7bce93a9576912978...ac7e78873ad6ed7631b5cc86c7784fde0a5aef73)

**Can attention read the pages directly?** During decode, step 04a copied
keys and values from separate pages into contiguous tensors. That copy
took time and required temporary GPU memory.

The [online softmax from step 02a](#step-02a---tiled-attention-with-online-softmax)
already processes K/V one block at a time. Now each [page](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73/mingpt/cache.py#L127)
is a block. Attention [updates the same running sums](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73/mingpt/model.py#L58)
across all pages, so each query gets a single softmax over the entire prefix
without copying K/V.

During prefill, the model computes K and V for the whole prompt at once.
SDPA can use those tensors directly while the cache stores them for later.
During decode, each new query needs the keys and values from earlier tokens.
This is where step 05a started reading pages directly.

In the [single-request benchmark](#greedy-generation), time per decode token
rose from **1.022 ms in 04a** to **6.046 ms in 05a**. Both used 36 MiB of KV cache.

### Batch results in PyTorch

The [batch benchmark](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73/benchmarks/batch.py#L31) uses the same 32 requests and
288 MiB KV budget as [step 04b](#step-04b---batch-benchmark).

| Step | Attention input | Batches × requests | Time for 32 requests | Output tokens/s |
| --- | --- | ---: | ---: | ---: |
| 04b | Gathered pages | 2 × 16 | 885.62 ms | 4,625.00 |
| 05a | Direct page reads | 2 × 16 | 9,443.66 ms | 433.73 |
| 05a | Static buffers | 4 × 8 | **464.06 ms** | **8,826.52** |

In step 05a, both caches produced identical outputs across all 4,096 generated tokens.

**Why did skipping the copy make step 05a slower?** Consider one layer
generating the next token for 16 requests, each with eight pages of K/V.

- **04b** copied the pages into two tensors, one for keys and one for values.
  PyTorch could then compute scores for all 16 requests in a single batched
  matrix multiplication.
- **05a** [looped over requests in Python](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73/mingpt/model.py#L49)
  and processed one page at a time. The same layer now needed **16 × 8 = 128
  small matrix multiplications** just to compute scores. Each page also
  triggered separate GPU operations to update the softmax sums.

Launching all those small operations cost more than the copy saved.
[Step 05b](#step-05b---pagedattention-in-triton-example-of-kernel-fusion)
moved the page loop into a GPU kernel, so Python could launch attention
once per layer for the whole batch. [Figure 5 of the PagedAttention paper](https://arxiv.org/pdf/2309.06180#page=5)
illustrates how a query reads keys and values from separate pages.

## Step 04b - Batch benchmark

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/5dc0d9b65efad3c7a22f42c7bce93a9576912978) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/31c9994b9f1498bb0737913b793cda43870af85f...5dc0d9b65efad3c7a22f42c7bce93a9576912978)

### Why does static need four batches and paged only two?

The [benchmark](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/5dc0d9b65efad3c7a22f42c7bce93a9576912978/benchmarks/batch.py#L31) gives each cache **288 MiB**.
It processes 16 short prompts, then 16 long ones. Each request
generates 128 new tokens.

**Static** reserves 36 MiB per request regardless of prompt length.
Only 8 requests fit at once (288 ÷ 36), so each group of 16 takes two batches.

**Paged** allocates 2.25 MiB at a time, enough for 128 tokens.
Each group of 16 fits in a single batch.

- **Short prompts** need 3 pages for 384 prompt tokens and 1 more for
  generation. All 16 requests use 16 × 4 × 2.25 = **144 MiB**.
- **Long prompts** need 7 pages for 896 prompt tokens and 1 more for
  generation. All 16 requests use 16 × 8 × 2.25 = **288 MiB**.

### Which cache finishes first?

| Cache | Batches × requests | Time for 32 requests | Output tokens/s |
| --- | ---: | ---: | ---: |
| Static | 4 × 8 | **509.25 ms** | **8,043.22** |
| Paged | 2 × 16 | 885.62 ms | 4,625.00 |

Halving the batch count still leaves 32 sequences to process. At each
generation step, every layer [gathers pages](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/5dc0d9b65efad3c7a22f42c7bce93a9576912978/mingpt/cache.py#L128) with
one `torch.cat` per sequence and one `torch.stack` per batch. A batch
of 16 still needs 16 separate gathers before attention can run.

In a separate check on the same prompts, increasing the paged batch size
from 8 to 16 cut total time from 1,039 to 819 ms (**21%**). Static took
466 ms with batches of 8 in that run.

<details>
<summary>How the batch benchmark runs</summary>

All 32 prompts start with the same 256 characters from the validation split
and have different endings. Both caches process every prompt in full.
Grouping prompts by length avoids padding. Each batch finishes before
the next starts, and the pool recycles the pages between batches.

Times include prefill and decode on the RTX 4090 in FP32. The benchmark
alternates which cache runs first and reports the median of 10 runs after
5 warm-ups. Throughput divides 4,096 generated tokens by total time in seconds.

</details>

## Step 04a - Paged KV cache

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/31c9994b9f1498bb0737913b793cda43870af85f) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/c88d59768289a35d61727dd52a2d2ed4d2c2c437...31c9994b9f1498bb0737913b793cda43870af85f)

**Why reserve 2,048 positions for a request that only needs 256?**
A **page** is a fixed-size block of memory. In this model, one page holds
the keys and values for 128 tokens across all six layers and occupies 2.25 MiB.

A request with 256 cached tokens fills two pages. Token 257 needs a third
page, leaving 127 slots for the tokens that follow. The static cache from
step 03 reserves 36 MiB for the full context from the start.

**How much fits in 36 MiB?** Consider four independent requests.

| Request | Cached tokens | Pages | Static KV (MiB) | Paged KV (MiB) |
| --- | ---: | ---: | ---: | ---: |
| A | 1,024 | 8 | 36 | 18 |
| B | 512 | 4 | 36 | 9 |
| C | 256 | 2 | 36 | 4.5 |
| D | 256 | 2 | 36 | 4.5 |
| **Total** | **2,048** | **16** | **144** | **36** |

All four requests fit in the same KV memory that one static cache reserves.

Each request keeps a [page table](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/31c9994b9f1498bb0737913b793cda43870af85f/mingpt/cache.py#L85) that lists its pages
in token order. This lets the [pool](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/31c9994b9f1498bb0737913b793cda43870af85f/mingpt/cache.py#L60) assign any free
page when a request grows and reuse it after the request finishes.

**What does paging cost?** The [single-request benchmark](#greedy-generation)
needs 16 pages, so both caches occupy 36 MiB. Before each attention call,
[`_gather`](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/31c9994b9f1498bb0737913b793cda43870af85f/mingpt/cache.py#L128) copies the pages into token order with
`torch.cat`. In a paired run, time per decode token rose from 0.852 ms
with static buffers to **1.022 ms** with paging. Reading directly from
the pages would avoid this copy.

See [Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/pdf/2309.06180#page=6)
for the mapping between logical and physical blocks.

## Step 03 - Static KV cache

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/c88d59768289a35d61727dd52a2d2ed4d2c2c437) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/82544d5a1ff958389b63cf1fb5f208a6d18c7784...c88d59768289a35d61727dd52a2d2ed4d2c2c437)

**Why copy the whole prefix to append one token?** In step 02b, each
`torch.cat` allocated a new tensor and copied all previous keys or values
into it. Across 511 decode steps and six layers, that adds up to **15.7 GiB**
of previously cached data copied during a single generation.

[StaticCache](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/c88d59768289a35d61727dd52a2d2ed4d2c2c437/mingpt/cache.py#L29) allocates space for 2,048 positions
per layer on the first write. Each subsequent update fills the next slots
in the same buffers.

```text
             Buffer             Visible to attention
Prefill      [A B C D _ _ _ _]  A B C D
Decode       [A B C D E _ _ _]  A B C D E
Decode       [A B C D E F _ _]  A B C D E F
```

[The update](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/c88d59768289a35d61727dd52a2d2ed4d2c2c437/mingpt/cache.py#L40) returns a view of the written prefix.
Attention sees exactly the same keys and values as before. The trade-off
is that even a short prompt reserves the full **36 MiB** cache.

**Did removing the copies speed up decode?** In two paired runs on the
RTX 4090, dynamic and static caches took 0.842 vs 0.862 ms per token,
then 0.850 vs 0.851 ms with the order reversed. The static cache kept
the same buffer addresses throughout generation, but this workload showed
no consistent speedup. Peak memory rose from 225.46 to 235.46 MiB.

See [Hugging Face's fixed-size cache guide](https://huggingface.co/docs/transformers/en/kv_cache#fixed-size-cache).

## Step 02b - PyTorch SDPA

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/82544d5a1ff958389b63cf1fb5f208a6d18c7784) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/cd78e59885260125cba9d672e544fbb4ec73b41c...82544d5a1ff958389b63cf1fb5f208a6d18c7784)

**SDPA** stands for **Scaled Dot-Product Attention**. Each query is compared
with each key using a dot product. Dividing by the square root of the head
size keeps the scores from growing too large before softmax. With 64
dimensions per head, this model divides each score by 8.

For training and prefill, the [attention layer](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/82544d5a1ff958389b63cf1fb5f208a6d18c7784/mingpt/model.py#L103)
replaces the Python loops from step 02a with a single SDPA call.
During decode, each head has just one query, so the model keeps the
direct calculation from step 02a.

**Which kernel ran?** PyTorch automatically selects a kernel for each
SDPA call based on the GPU, data type, tensor shapes and mask. On the
RTX 4090, PyTorch 2.9.1 selected **memory-efficient attention** for our
FP32 inputs. Compared with step 02a, [time to first token](#greedy-generation)
fell from 31.805 to **3.242 ms** and [peak training memory](#training-step-comparison)
fell from 14,125.67 to **4,501.48 MiB**.

**Why keep FP32?** Step 00 used FP32. Keeping the same precision makes
it easier to isolate the effect of changing the attention implementation.
Forcing FlashAttention with [`sdpa_kernel`](https://docs.pytorch.org/docs/2.9/generated/torch.nn.attention.sdpa_kernel.html)
failed on this setup because the kernel required FP16 or BF16 inputs.

In a separate experiment, the entire model ran in BF16 with SDPA for
both prefill and decode. PyTorch selected FlashAttention and generation
reached **1,361.60 tokens/s**. Step 09 revisits BF16 with paged decode in Triton.

**Why keep direct attention for decode?** Generating 512 tokens takes
one prefill pass and 511 sequential decode steps. In a separate experiment,
using memory-efficient attention for decode raised the time per token
from 0.930 to 1.644 ms.
That extra 0.714 ms repeated 511 times added about **365 ms** to generation.

The GPU profiler offers a clue. With one query per head and 1,792 keys,
the FP32 SDPA kernel launched just six CUDA thread blocks, one per head.
That limits parallelism. On the same Q, K and V tensors, one layer's
attention took 215.51 µs with SDPA and 17.78 µs with direct attention.

**Can one query use more of the GPU?** [Flash-Decoding](https://pytorch.org/blog/flash-decoding/)
splits the cached keys and values into chunks along the sequence dimension.
Multiple GPU blocks can then work on the same query in parallel. A final
reduction rescales and combines their partial results, much like the running
sums in [step 02a](#step-02a---tiled-attention-with-online-softmax).
This step keeps the single-row calculation and leaves Flash-Decoding
as further reading.

See [Attention Is All You Need, Section 3.2.1](https://arxiv.org/pdf/1706.03762#page=4)
for the equation and the [PyTorch SDPA documentation](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)
for masking and kernel selection.

## Step 02a - Tiled attention with online softmax

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/cd78e59885260125cba9d672e544fbb4ec73b41c) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/af19a7c36da679e15e1a89635de26ff214eefd8f...cd78e59885260125cba9d672e544fbb4ec73b41c)

**How can attention process a row in blocks if softmax needs the whole row?**

Each row of the score matrix $S$ compares one query with every key.
For a query $q$, the score for key $k_j$ is their scaled dot product.

$$
S = \frac{QK^\top}{\sqrt{d_k}},
\qquad s_j = \frac{q \cdot k_j}{\sqrt{d_k}}
$$

Softmax turns the scores for all visible keys into weights that sum to 1.
Even the weight of the **first** key depends on the **last** score through
the shared denominator.

$$
p_j = \frac{e^{s_j}}{\sum_i e^{s_i}}
    = \frac{e^{s_j - m}}{\sum_i e^{s_i - m}},
\qquad m = \max_i s_i
$$

Subtracting the row maximum keeps the largest exponential at 1. This avoids
overflow. The common factor $e^{-m}$ cancels, so the weights stay the same.

Attention uses those weights to average the value vectors. Writing the
result as a single fraction shows what the code needs to accumulate.

$$
\mathrm{output} = \sum_j p_j v_j
= \frac{\sum_j e^{s_j - m} v_j}{\sum_j e^{s_j - m}}
$$

For each query, [tiled_attention](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/cd78e59885260125cba9d672e544fbb4ec73b41c/mingpt/model.py#L49) keeps the running
maximum `row_max` and the two sums in this fraction, `numerator` and
`denominator`. If a new block raises the maximum, every earlier term
changes by the same factor.

$$
e^{s_j - m_{\mathrm{new}}}
= e^{s_j - m_{\mathrm{old}}} \times e^{m_{\mathrm{old}} - m_{\mathrm{new}}}
$$

The code multiplies both sums by that factor (`rescale`), adds the new
block's contributions and moves on. After the last block,
one division gives the output for the query.

During prefill, step 01 builds a 1,536 × 1,536 score matrix per head.
Step 02a only needs one 128 × 128 block of scores at a time.

In the [generation benchmark](#greedy-generation), peak memory fell from
304.21 to **225.46 MiB**. The trade-off is visible in TTFT, which rose from
5.344 to 31.805 ms. This implementation demonstrates the algorithm in
PyTorch. Its Python loops launch many small GPU operations that a fused
FlashAttention kernel combines. [Single-token decode](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/cd78e59885260125cba9d672e544fbb4ec73b41c/mingpt/model.py#L103)
still uses the step 01 calculation because it only needs one row of scores.

**Papers**

- [Online normalizer calculation for softmax](https://arxiv.org/pdf/1805.02867#page=3) (Milakov and Gimelshein, 2018) - Algorithm 3 shows how to update the maximum and denominator together.
- [FlashAttention](https://arxiv.org/abs/2205.14135) (Dao et al., 2022) - Section 3 explains how tiling reduces data movement between GPU memory and on-chip storage.
- [FlashAttention-2](https://arxiv.org/pdf/2307.08691#page=6) (Dao, 2023) - Algorithm 1 most closely matches this loop. Each query block accumulates a weighted sum and divides once at the end.

## Step 01 - Dynamic KV cache

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/af19a7c36da679e15e1a89635de26ff214eefd8f) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/b33be9e7af0b39ddf4421826e1d2a508238cf158...af19a7c36da679e15e1a89635de26ff214eefd8f)

**Why process the same four characters twice?** Once the model has read
`A B C D`, causal attention prevents the next character, `E`, from changing
the earlier representations. Each layer can reuse its keys and values.

```text
                         New queries     Keys and values used
First pass (prefill)     A B C D         A B C D
Next pass (decode)               E       A B C D E
```

[DynamicCache.update](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/af19a7c36da679e15e1a89635de26ff214eefd8f/mingpt/cache.py#L14) appends the new keys and values
with `torch.cat`. The [attention layer](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/af19a7c36da679e15e1a89635de26ff214eefd8f/mingpt/model.py#L62) uses the last
rows of the causal mask when several new characters arrive together.

```python
model.eval()
output = model.generate(prompt, max_new_tokens=512)
```

In the [generation benchmark](#greedy-generation), both versions process the
full prompt before predicting the first token. TTFT changed by just 0.044 ms,
within run-to-run variation. For each subsequent token, the model processes
one new position. TPOT fell from 7.797 ms to 0.846 ms and throughput rose
**9.11×**.

Peak memory fell from 366.84 MiB to 304.21 MiB because the largest attention
matrix now occurs during prefill. The cache itself takes 35.98 MiB at 2,047
positions per layer. Growing it with `torch.cat` still copies the entire
prefix on every append.

See [Hugging Face's caching guide](https://huggingface.co/docs/transformers/cache_explanation)
and [Karpathy's original generation loop](https://github.com/karpathy/minGPT/blob/37baab71b9abea1b76ab957409a1cc2fbfba8a26/mingpt/model.py#L283).

## Step 00 - Baseline

[Show the code](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/b33be9e7af0b39ddf4421826e1d2a508238cf158) · [Show the changes](https://github.com/p4vv37/minGPT-beyond-the-basics/compare/63a5b4991565e867bd4ad8f8407e3056d1e9916f...b33be9e7af0b39ddf4421826e1d2a508238cf158)

[Karpathy's original model](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/b33be9e7af0b39ddf4421826e1d2a508238cf158/mingpt/model.py) learns to predict the next character
in Tiny Shakespeare. This step adds a [benchmark](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/b33be9e7af0b39ddf4421826e1d2a508238cf158/benchmarks/run.py) to measure
training and generation before changing the model.

The [generation loop](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/b33be9e7af0b39ddf4421826e1d2a508238cf158/mingpt/model.py#L283) keeps no keys or values between
passes. After reading `A B C D` and predicting `E`, the model reads all of
`A B C D E` to predict the next character.

In the [generation benchmark](#greedy-generation), the first pass reads 1,536
characters. The last reads 2,047 and predicts character 2,048. As the prefix
grows, later tokens can cost more to generate. Median TTFT was 5.300 ms
and estimated TPOT was 7.797 ms for the remaining 511 tokens.

## Sample output

**Prompt** · [Hamlet, Act 3, Scene 1](https://www.folger.edu/explore/shakespeares-works/hamlet/read/3/1/)

> HAMLET:<br>
> To be, or not to be, that is the question:<br>
> Whether 'tis nobler in the mind to suffer<br>
> The slings and arrows of outrageous fortune,

**Step 09 continuation (BF16 GQA)** · Sampling at temperature 0.8, seed 42, excerpt

```text
Which was the kinn with upon distraught,
And she when I make with lap with so behalor,
Speak the stacking, be sick the king, with weps
That anger terms, and happy the change dead.

COROLAOLUCE:
Where subject a man, gentlemen? which one 'Romagine!

TYBALT:
```

Steps 00 through 06 shared the same weights and produced the same
[earlier continuation](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/6f20b244d21698c0a474f4ff7fdd49653c7e0d2a/README.md#sample-output).
[Step 07](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/ea24cbc71dc312b41430b0ee296c0b5b372b1893/README.md#sample-output) and [step 08](https://github.com/p4vv37/minGPT-beyond-the-basics/blob/8d339d1dffd7614e858f2fb640ccd90fbad25495/README.md#sample-output) used earlier checkpoints with the same prompt and sampling settings.

## Run the benchmark

Install PyTorch and NumPy. Both generation benchmarks require CUDA and
[Triton](https://triton-lang.org/main/getting-started/installation.html)
(tested with 3.5.1). The [paged decode path](mingpt/model.py#L180)
requires CUDA even for a single request. For CPU generation, use
[step 05a](https://github.com/p4vv37/minGPT-beyond-the-basics/tree/ac7e78873ad6ed7631b5cc86c7784fde0a5aef73).

The [decode kernel](mingpt/paged_decode.py#L103) supports BF16 and FP32 and requires power-of-two
head and page sizes. The benchmark uses 64 channels per head and 128 tokens
per page. PyTorch handles multiple new tokens after a cached prefix.
Training and full prefill still use SDPA for attention.

Run these commands from the repository root.

```bash
curl -fL --create-dirs https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o projects/chargpt/input.txt
python -m benchmarks.run --train
python -m benchmarks.run --generate
```

[`KV_HEADS`](benchmarks/run.py#L17) defaults to 2 (GQA). Set it to 1 for MQA
or 6 for MHA and rerun both commands. Each setting changes the shape of the
[projection weights](mingpt/model.py#L72) and gets its own checkpoint.
The default requires a BF16-capable GPU. To compare generation on the same
checkpoint, change [`INFERENCE_DTYPE`](benchmarks/run.py#L19) to `torch.float32`
and rerun `--generate`. This replaces the previous generation results.

With BF16, full and partial prefill can round scores differently. A single
different greedy choice changes the input for every subsequent step.
In the prefix benchmark, all 32 first tokens matched with reuse on and off,
but only 7 of 32 complete BF16 continuations matched. FP32 still requires
exact agreement and matched all 4,096 tokens.

- `python -m benchmarks.batch` compares static and paged caches under a fixed KV budget with prefix reuse off (`batch.json`).
- `python -m benchmarks.batch --prefix` compares sequential requests with prefix reuse off and on (`prefix.json`).

Training saves `model.pt` and `train.json` in `benchmark-results/bf16/kv-2/` for GQA. Generation
loads the checkpoint in a fresh process and writes `generate.json` and
`sample.txt`. The [settings at the top of the script](benchmarks/run.py#L13)
control the data path, output directory and number of runs. Change `OUT`
to keep a separate run.

## Benchmark results

| Setting | Value |
| --- | --- |
| Dataset | [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), one token per character |
| Parameters | 11,483,904 through step 06, 10,697,472 with RoPE, 10,301,184 with GQA, 10,005,504 with MQA |
| Architecture | 6 layers, 6 query heads, embedding size 384 |
| Context | 2,048 characters |
| Training settings | Seed 42, dropout 0, FP32 through step 08, mixed BF16/FP32 in step 09 |
| Hardware and software | RTX 4090, PyTorch 2.9.1, CUDA 12.8 |

Peak memory is the maximum [tensor memory allocated by PyTorch](https://docs.pytorch.org/docs/stable/notes/cuda#memory-management)
in each process. The six [causal masks](mingpt/model.py#L79) occupy 96 MiB in FP32
and 48 MiB in BF16 at this context length.

### Training

By default, `--train` runs 2,500 AdamW steps on the first 90% of the text at a
learning rate of 0.0003. Each batch contains 8 sequences of 2,048 characters, for a total of
40,960,000 training tokens. The table shows training loss on the first and last
batches and validation loss on one fixed batch from the remaining 10%.

| Step | Time (s) | Tokens/s | Peak MiB | Training loss | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 00 Baseline | 534.11 | 76,689 | 10,703.14 | 4.277 → 1.233 | 4.282 → 1.524 |
| 07 RoPE | 253.22 | 161,760 | 4,501.28 | 4.202 → 0.551 | 4.210 → 2.222 |
| 08 MHA (reference) | 246.33 | 166,278 | 4,510.16 | 4.277 → 1.231 | 4.282 → 1.514 |
| 08 GQA | 244.78 | 167,337 | 4,591.64 | 4.171 → 1.269 | 4.171 → 1.491 |
| 08 MQA | 246.11 | 166,429 | 4,540.26 | 4.206 → 1.221 | 4.207 → 1.503 |
| 09 GQA mixed precision | 128.51 | 318,728 | 3,655.01 | 4.171 → 1.270 | 4.171 → 1.498 |

The baseline row covers the first 2,500 steps of a 5,000-step experiment used
to choose the default. Of the checkpoints saved every 500 steps, the one at
step 2,500 had the lowest loss on the full validation split (1.565).

Steps 01 through 06 reuse the step 00 checkpoint. Steps 07 through 09 train from scratch.
Step 09 measures validation loss in FP32. Mixed precision cut GQA training
time from 244.78 to 128.51 seconds on the same token budget.
The switch to SDPA in step 02b also affects training time and memory use.

#### Training step comparison

Does tiling also save memory during training? In a separate check, all three
versions started from the same initialization and used the same fixed batch
of 8 × 2,048 random tokens. Each update included a forward pass, backward
pass, gradient clipping and an AdamW step. Times are averages over 20 updates
after 5 warm-ups.

| Step | Time per update (ms) | Peak MiB |
| --- | ---: | ---: |
| 01 Dynamic KV cache (cache off during training) | 219.66 | 10,697.05 |
| 02a Tiled attention | 377.92 | 14,125.67 |
| 02b SDPA auto | **96.04** | **4,501.48** |

All three versions train on complete sequences, so all token positions can be
processed in parallel. The KV cache used to generate one token at a time
stays off throughout training.

During inference, step 02a can discard each block's scores after updating
the running sums.
During training, PyTorch autograd saves intermediate tensors from many
blocks to compute gradients. [FlashAttention](https://arxiv.org/abs/2205.14135)
saves memory by recomputing scores and softmax probabilities from Q and K
during the backward pass.

### Greedy generation

The timed prompt is the first 1,536 characters of the validation split. The Hamlet
sample above runs separately. To produce 512 new characters, [GPT.generate](mingpt/model.py#L438)
makes 512 forward passes. The baseline processes 917,248 input positions
across those passes. Caching reduces that to 1,536 prompt positions plus 511
single-token inputs. The last prediction never goes back into the model.

| Step | TTFT (ms) | TPOT (ms) | Tokens/s | P95 (ms) | Peak MiB | KV cache MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 Baseline | 5.300 | 7.797 | 128.33 | 4,007.92 | 366.84 | **0** |
| 01 Dynamic KV cache | 5.344 | 0.846 | 1,169.66 | 442.60 | 304.21 | 35.98 |
| 02a Tiled attention | 31.805 | 0.889 | 1,053.12 | 507.92 | 225.46 | 35.98 |
| 02b SDPA prefill + direct decode | 3.242 | 0.930 | 1,069.91 | 491.35 | 225.46 | 35.98 |
| 03 Static KV cache | 3.311 | 0.851 | 1,168.63 | 455.47 | 235.46 | 36.00 |
| 04a Paged KV cache | 3.565 | 1.022 | 973.79 | 541.07 | 225.46 | 36.00 |
| 05a PagedAttention in PyTorch | 3.550 | 6.046 | 165.53 | 3,286.79 | 225.46 | 36.00 |
| 05b PagedAttention in Triton | 3.211 | 0.780 | 1,274.02 | 406.20 | 225.46 | 36.00 |
| 06 Prefix caching (reuse off) | 3.228 | 0.783 | 1,269.57 | 408.66 | 225.46 | 36.00 |
| 07 RoPE | 3.504 | 1.220 | 816.42 | 631.40 | 217.14 | 36.00 |
| 08 MHA (reference) | 3.260 | 0.775 | 1,281.67 | 411.73 | 220.96 | 36.00 |
| 08 GQA | 3.286 | 0.788 | 1,262.00 | 417.58 | 197.19 | 12.00 |
| 08 MQA | 3.156 | 0.751 | 1,322.89 | 408.93 | 191.57 | 6.00 |
| 09 GQA FP32 reference | 3.197 | 0.775 | 1,281.96 | **401.72** | 197.19 | 12.00 |
| 09 GQA BF16 | **1.089** | **0.745** | **1,340.36** | 405.40 | **104.31** | 6.00 |

The table keeps the original measurements for earlier steps. Individual step
descriptions include paired runs to compare implementations under similar conditions.

**Bold** marks the best measured value in each column. The TTFT difference
between steps 00 and 01 was within run-to-run variation.

TTFT and full generation benchmarks use a batch size of 1 and 5 warm-up runs each.
The median duration of 20 full 512-token runs is saved as `median_ms` in `generate.json`.

- **Time to first token (TTFT)** is the median of 100 one-token runs. It includes
  processing the prompt already on the device and choosing the first token.
- **Time per output token (TPOT)** estimates the average time per token after
  the first using `(median_ms - TTFT) / 511`.
  A separate pass records all 512 step times in `generate.json`.
- **Tokens/s** includes the first token and equals `512 × 1000 / median_ms`.
- **P95** is the 95th percentile of the 20 full generation times.
- **KV cache** reports the size of the allocated key and value buffers.
  The baseline has no cache. Peak memory includes temporary tensors.

## Related projects

- [nanoGPT](https://github.com/karpathy/nanoGPT) - training and reproducing GPT models
- [nanoGPT-inference](https://github.com/czhou578/nanoGPT-inference) - standalone inference experiments
- [Building from Scratch](https://github.com/garg-aayush/building-from-scratch) - GPT-2 training, tokenization and inference optimizations
- [Inferno](https://github.com/yashkothari42/inferno) - building an inference engine in Rust
- [NanoServe](https://github.com/pjdurden/nanoserve) - serving, scheduling and Triton kernels
- [LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch) - implementing language models in PyTorch

## Credits

Andrej Karpathy wrote the [original minGPT](https://github.com/karpathy/minGPT/tree/37baab71b9abea1b76ab957409a1cc2fbfba8a26).
See his [original README](https://github.com/karpathy/minGPT/blob/37baab71b9abea1b76ab957409a1cc2fbfba8a26/README.md)
and the [MIT license](LICENSE).
