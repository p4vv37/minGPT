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
