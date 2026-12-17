import torch


class DynamicCache:
    """One (key, value) pair per layer for a single sequence or batch."""

    def __init__(self, num_layers):
        self.layers = [None] * num_layers

    def __len__(self):
        first = self.layers[0]
        return 0 if first is None else first[0].size(-2)

    def update(self, layer, k, v):
        # Append along the token dimension of (batch, heads, tokens, head_size).
        past = self.layers[layer]
        if past is None:
            # K and V are views into the combined QKV tensor.
            # Clone them so the cache does not retain Q's storage.
            k, v = k.clone(), v.clone()
        else:
            past_k, past_v = past
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        self.layers[layer] = (k, v)
        return k, v


class StaticCache:
    """Allocate K and V once per layer and append new tokens in place."""

    def __init__(self, num_layers, capacity):
        self.capacity = capacity
        self.layers = [None] * num_layers
        self.lengths = [0] * num_layers

    def __len__(self):
        return self.lengths[0]

    def update(self, layer, k, v):
        batch, heads, tokens, head_size = k.shape
        start = self.lengths[layer]
        end = start + tokens
        if end > self.capacity:
            raise ValueError(f"KV cache needs {end} positions, capacity is {self.capacity}")

        if self.layers[layer] is None:
            shape = (batch, heads, self.capacity, head_size)
            self.layers[layer] = (k.new_empty(shape), v.new_empty(shape))

        keys, values = self.layers[layer]
        keys[:, :, start:end] = k
        values[:, :, start:end] = v
        self.lengths[layer] = end

        # Give attention a view of the written prefix. The remaining slots are uninitialized.
        return keys[:, :, :end], values[:, :, :end]


class PagePool:
    """Physical pages shared by requests to the same model."""

    def __init__(self, num_layers, page_size=128):
        if page_size <= 0:
            raise ValueError("Page size must be positive")
        self.num_layers = num_layers
        self.page_size = page_size
        self.pages = []
        self.free_pages = []

    def allocate(self, k):
        if self.free_pages:
            return self.free_pages.pop()

        # Each page stores K and V for the same token positions in every layer.
        heads, _, head_size = k.shape
        shape = (self.num_layers, 2, heads, self.page_size, head_size)
        self.pages.append(k.new_empty(shape))
        return len(self.pages) - 1

    def release(self, page_ids):
        self.free_pages.extend(page_ids)


class PagedCache:
    """One page table per sequence in a batch that advances together."""

    def __init__(self, pool, batch_size):
        self.pool = pool
        self.tables = [[] for _ in range(batch_size)]
        self.lengths = [0] * pool.num_layers

    def __len__(self):
        return self.lengths[0]

    def free(self):
        for table in self.tables:
            self.pool.release(table)
            table.clear()
        self.lengths = [0] * self.pool.num_layers

    def update(self, layer, k, v):
        if k.size(0) != len(self.tables):
            raise ValueError("Batch size must match the number of page tables")

        start = self.lengths[layer]
        end = start + k.size(-2)
        for table, keys, values in zip(self.tables, k, v):
            self._write(table, layer, start, keys, values)
        self.lengths[layer] = end
        return self._gather(layer, end)

    def _write(self, table, layer, start, k, v):
        # Fill the current page before requesting another one.
        page_size = self.pool.page_size
        page, offset = divmod(start, page_size)
        while k.size(-2) > 0:
            if page == len(table):
                table.append(self.pool.allocate(k))
            physical_page = table[page]
            keys, values = self.pool.pages[physical_page][layer]
            count = min(page_size - offset, k.size(-2))
            keys[:, offset:offset + count] = k[:, :count]
            values[:, offset:offset + count] = v[:, :count]
            k, v = k[:, count:], v[:, count:]
            page, offset = page + 1, 0

    def _gather(self, layer, end):
        # Ordinary attention expects K and V in token order, regardless of physical page IDs.
        sequences = []
        for table in self.tables:
            blocks = [self.pool.pages[page][layer] for page in table]
            # Read only the written part of the last page, which may have been reused.
            last_count = end - (len(table) - 1) * self.pool.page_size
            blocks[-1] = blocks[-1][:, :, :last_count]
            sequences.append(torch.cat(blocks, dim=-2))

        # (K/V, batch, heads, tokens, head_size)
        if len(sequences) == 1:
            # Add the batch dimension without copying the sequence.
            kv = sequences[0].unsqueeze(1)
        else:
            kv = torch.stack(sequences, dim=1)
        return kv.unbind(0)
