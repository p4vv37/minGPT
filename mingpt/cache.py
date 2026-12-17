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
