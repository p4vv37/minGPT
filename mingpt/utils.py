
import os
import sys
import json
import random
from ast import literal_eval

import numpy as np
import torch

# -----------------------------------------------------------------------------

class DynamicCache:
    """One (key, value) pair per layer, each shaped (batch, heads, tokens, head_size)."""

    def __init__(self, num_layers):
        # cache is lazily filled: cache[i] is None until layer i runs for the first time
        self._cache = [None] * num_layers

    def __len__(self):
        """ number of tokens seen so far (0 before the first forward call) """
        return 0 if self._cache[0] is None else self._cache[0][0].size(-2)

    def __getitem__(self, layer_idx):
        return self._cache[layer_idx]

    def update(self, layer_idx, key, value):
        """Append new tokens along the sequence dimension and return the full prefix."""
        past = self._cache[layer_idx]
        if past is not None:
            past_key, past_value = past
            key = torch.cat([past_key, key], dim=-2)      # (B, nh, T_past+T_new, hs)
            value = torch.cat([past_value, value], dim=-2)
        self._cache[layer_idx] = (key, value)
        return key, value

# -----------------------------------------------------------------------------

class StaticCache:
    """Preallocate K/V once per layer on first use. Only the filled prefix is visible."""

    def __init__(self, num_layers, capacity):
        self.capacity = capacity
        self.buffers = [None] * num_layers
        self.lengths = [0] * num_layers

    def __len__(self):
        return self.lengths[0]

    def __getitem__(self, layer_idx):
        key, value = self.buffers[layer_idx]
        end = self.lengths[layer_idx]
        return key[:, :, :end], value[:, :, :end]

    def update(self, layer_idx, key, value):
        batch, heads, tokens, head_size = key.shape
        start = self.lengths[layer_idx]
        end = start + tokens
        if end > self.capacity:
            raise ValueError("KV cache capacity exceeded")

        if self.buffers[layer_idx] is None:
            shape = (batch, heads, self.capacity, head_size)
            self.buffers[layer_idx] = (key.new_empty(shape), value.new_empty(shape))

        keys, values = self.buffers[layer_idx]
        keys[:, :, start:end] = key
        values[:, :, start:end] = value
        self.lengths[layer_idx] = end
        return self[layer_idx]

# -----------------------------------------------------------------------------

class PagedCache:
    """One page table per sequence. Each physical page holds K/V for all layers."""

    def __init__(self, num_layers, page_size):
        self.num_layers = num_layers
        self.page_size = page_size
        self.pages = []
        self.free_pages = []
        self.page_table = {}
        self.prefixes = {}  # (previous page ID, token IDs) -> physical page ID
        self.refs = []      # one reference per sequence and one per indexed page
        self.lengths = {}

    def __len__(self):
        # GPT advances all sequences in a batch together.
        return next(iter(self.lengths.values()))[0] if self.lengths else 0

    def free(self, seq):
        for page_id in self.page_table.pop(seq):
            self.refs[page_id] -= 1
            if self.refs[page_id] == 0:
                self.free_pages.append(page_id)
        del self.lengths[seq]

    def reuse_prefix(self, seq, tokens):
        """Attach complete pages, leaving at least one token to compute logits."""
        table = []
        previous = None
        for end in range(self.page_size, len(tokens), self.page_size):
            block = tuple(tokens[end-self.page_size:end])
            page = self.prefixes.get((previous, block))
            if page is None:
                break
            self.refs[page] += 1
            table.append(page)
            previous = page

        self.page_table[seq] = table
        reused = len(table) * self.page_size
        self.lengths[seq] = [reused] * self.num_layers
        return reused

    def remember_prefix(self, seq, tokens):
        """Index only full prompt pages after all layers have written their K/V."""
        previous = None
        for end in range(self.page_size, len(tokens) + 1, self.page_size):
            block = tuple(tokens[end-self.page_size:end])
            key = (previous, block)
            if key not in self.prefixes:
                page = self.page_table[seq][end // self.page_size - 1]
                self.prefixes[key] = page
                self.refs[page] += 1
            previous = self.prefixes[key]

    def append(self, seq, layer, key, value):
        # A single sequence has shape (heads, tokens, head_size).
        if seq not in self.page_table:
            self.page_table[seq] = []
            self.lengths[seq] = [0] * self.num_layers
        table = self.page_table[seq]
        heads, tokens, dim = key.shape
        for t in range(tokens):
            page, offset = divmod(self.lengths[seq][layer], self.page_size)
            if page == len(table):
                if not self.free_pages:
                    shape = (self.num_layers, heads, self.page_size, dim)
                    self.pages.append((key.new_empty(shape), value.new_empty(shape)))
                    self.free_pages.append(len(self.pages) - 1)
                    self.refs.append(0)
                table.append(self.free_pages.pop())
                self.refs[table[-1]] += 1

            keys, values = self.pages[table[page]]
            keys[layer, :, offset] = key[:, t]
            values[layer, :, offset] = value[:, t]
            self.lengths[seq][layer] += 1

    def iter_pages(self, seq, layer):
        """Yield views of valid tokens only, including a partially filled last page."""
        remaining = self.lengths[seq][layer]
        for page_id in self.page_table[seq]:
            keys, values = self.pages[page_id]
            count = min(remaining, self.page_size)
            yield keys[layer, :, :count], values[layer, :, :count]
            remaining -= count
            if remaining == 0:
                break

    def __getitem__(self, layer):
        # Gather pages in logical order for ordinary attention.
        def gather(seq, kv):
            blocks = [self.pages[p][kv][layer] for p in self.page_table[seq]]
            return torch.cat(blocks, dim=1)[:, :self.lengths[seq][layer]]

        return tuple(torch.stack([gather(seq, kv) for seq in sorted(self.lengths)])
                     for kv in (0, 1))

    def update(self, layer_idx, key, value):
        for seq in range(key.size(0)):
            self.append(seq, layer_idx, key[seq], value[seq])
        return self[layer_idx]

# -----------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_logging(config):
    """ monotonous bookkeeping """
    work_dir = config.system.work_dir
    # create the work directory if it doesn't already exist
    os.makedirs(work_dir, exist_ok=True)
    # log the args (if any)
    with open(os.path.join(work_dir, 'args.txt'), 'w') as f:
        f.write(' '.join(sys.argv))
    # log the config itself
    with open(os.path.join(work_dir, 'config.json'), 'w') as f:
        f.write(json.dumps(config.to_dict(), indent=4))

class CfgNode:
    """ a lightweight configuration class inspired by yacs """
    # TODO: convert to subclass from a dict like in yacs?
    # TODO: implement freezing to prevent shooting of own foot
    # TODO: additional existence/override checks when reading/writing params?

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __str__(self):
        return self._str_helper(0)

    def _str_helper(self, indent):
        """ need to have a helper to support nested indentation for pretty printing """
        parts = []
        for k, v in self.__dict__.items():
            if isinstance(v, CfgNode):
                parts.append("%s:\n" % k)
                parts.append(v._str_helper(indent + 1))
            else:
                parts.append("%s: %s\n" % (k, v))
        parts = [' ' * (indent * 4) + p for p in parts]
        return "".join(parts)

    def to_dict(self):
        """ return a dict representation of the config """
        return { k: v.to_dict() if isinstance(v, CfgNode) else v for k, v in self.__dict__.items() }

    def merge_from_dict(self, d):
        self.__dict__.update(d)

    def merge_from_args(self, args):
        """
        update the configuration from a list of strings that is expected
        to come from the command line, i.e. sys.argv[1:].

        The arguments are expected to be in the form of `--arg=value`, and
        the arg can use . to denote nested sub-attributes. Example:

        --model.n_layer=10 --trainer.batch_size=32
        """
        for arg in args:

            keyval = arg.split('=')
            assert len(keyval) == 2, "expecting each override arg to be of form --arg=value, got %s" % arg
            key, val = keyval # unpack

            # first translate val into a python object
            try:
                val = literal_eval(val)
                """
                need some explanation here.
                - if val is simply a string, literal_eval will throw a ValueError
                - if val represents a thing (like an 3, 3.14, [1,2,3], False, None, etc.) it will get created
                """
            except ValueError:
                pass

            # find the appropriate object to insert the attribute into
            assert key[:2] == '--'
            key = key[2:] # strip the '--'
            keys = key.split('.')
            obj = self
            for k in keys[:-1]:
                obj = getattr(obj, k)
            leaf_key = keys[-1]

            # ensure that this attribute exists
            assert hasattr(obj, leaf_key), f"{key} is not an attribute that exists in the config"

            # overwrite the attribute
            print("command line overwriting config attribute %s with %s" % (key, val))
            setattr(obj, leaf_key, val)
