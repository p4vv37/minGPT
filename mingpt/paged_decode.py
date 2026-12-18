"""Fused KV write and paged attention for one FP32 or BF16 token per sequence."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["past", "layer"])
def _decode(Q, K, V, Pages, Out, past, layer, q_stride: tl.constexpr, kv_stride: tl.constexpr,
            H: tl.constexpr, KV: tl.constexpr, D: tl.constexpr, P: tl.constexpr):
    # Adjacent query heads read the same KV head.
    seq, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    group_size = H // KV
    kv_head = head // group_size
    q = tl.load(Q + seq * q_stride + head * D + d)
    src = seq * kv_stride + kv_head * D + d
    k = tl.load(K + src)
    v = tl.load(V + src)
    pages = past // P + 1
    table = Pages + seq * pages
    # Each page stores [layer, K or V, head, token, channel].
    offset = (layer * 2 * KV + kv_head) * P * D
    last = tl.load(table + pages - 1).to(K.dtype)
    slot = last + offset + (past % P) * D + d
    # Only the first query head in each group writes the shared slot.
    if head % group_size == 0:
        tl.store(slot, k)
        tl.store(slot + KV * P * D, v)

    # Store K/V in their original dtype, but accumulate scores and softmax in FP32.
    q = q.to(tl.float32)
    k = k.to(tl.float32)
    maximum = tl.sum(q * k, 0) * (D ** -0.5)
    denominator = 1.0
    numerator = v.to(tl.float32)
    t = tl.arange(0, P)
    for i in range(0, tl.cdiv(past, P)):
        page = tl.load(table + i).to(K.dtype)
        ptr = page + offset + t[:, None] * D + d[None, :]
        valid = i * P + t < past
        keys = tl.load(ptr, valid[:, None], other=0.).to(tl.float32)
        scores = tl.sum(keys * q[None, :], 1) * (D ** -0.5)
        scores = tl.where(valid, scores, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(scores, 0))
        rescale = tl.exp(maximum - new_max)
        weights = tl.exp(scores - new_max)
        values = tl.load(ptr + KV * P * D, valid[:, None], other=0.).to(tl.float32)
        numerator = numerator * rescale + tl.sum(weights[:, None] * values, 0)
        denominator = denominator * rescale + tl.sum(weights, 0)
        maximum = new_max
    tl.store(Out + (seq * H + head) * D + d, numerator / denominator)


@triton.jit(do_not_specialize=["layer"])
def _write_prompt(K, V, Pages, layer, T, stride_batch, stride_token,
                  H: tl.constexpr, D: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr):
    # One program copies all heads of one prompt token.
    seq, token = tl.program_id(0), tl.program_id(1)
    index = seq * tl.cdiv(T, P) + token // P
    page = tl.load(Pages + index).to(K.dtype)
    channel = tl.arange(0, BLOCK)
    src = seq * stride_batch + token * stride_token + channel
    dst = ((layer * 2 * H + channel // D) * P + token % P) * D + channel % D
    valid = channel < H * D
    tl.store(page + dst, tl.load(K + src, valid, other=0.), valid)
    tl.store(page + dst + H * P * D, tl.load(V + src, valid, other=0.), valid)


def _prepare_pages(cache, k, layer, length):
    B, H, _, D = k.shape
    pool = cache.pool
    if B != len(cache.tables):
        raise ValueError("Batch size must match the number of page tables")

    if layer == 0:
        count = triton.cdiv(length, pool.page_size)
        for table in cache.tables:
            while len(table) < count:
                table.append(pool.allocate(k[0]))

    # Upload only when the page table changes, then reuse it across layers.
    if cache.addresses is None or cache.addresses.size(1) != len(cache.tables[0]):
        # These pointers stay valid while the pool owns the page tensors.
        addresses = []
        for table in cache.tables:
            pages = [pool.pages[i] for i in table]
            for page in pages:
                if (page.device != k.device or page.dtype != k.dtype
                        or page.shape != (pool.num_layers, 2, H, pool.page_size, D)):
                    raise ValueError("KV page layout must match the current model")
            addresses.append([page.data_ptr() for page in pages])
        cache.addresses = torch.tensor(addresses, device=k.device, dtype=torch.int64)


def write_prompt(k, v, cache, layer):
    B, H, T, D = k.shape
    _prepare_pages(cache, k, layer, T)
    _write_prompt[(B, T)](k, v, cache.addresses, layer, T, k.stride(0), k.stride(2),
                          H, D, cache.pool.page_size, triton.next_power_of_2(H * D))
    cache.lengths[layer] = T


def decode(q, k, v, cache, layer, past):
    B, H, T, D = q.shape
    pool = cache.pool
    if T != 1 or not q.is_cuda or q.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Triton paged decode requires a single FP32 or BF16 token per sequence on CUDA")
    # tl.arange builds one block along each of these dimensions.
    if D & (D - 1) or pool.page_size & (pool.page_size - 1):
        raise ValueError("Triton paged decode requires power-of-two head and page sizes")
    _prepare_pages(cache, k, layer, past + 1)
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    _decode[(B, H)](q, k, v, cache.addresses, out, past, layer, q.stride(0), k.stride(0),
                    H, k.size(1), D, pool.page_size, num_warps=4)
    cache.lengths[layer] = past + 1
    return out
