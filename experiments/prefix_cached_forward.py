"""Reuse a shared exact token prefix in native causal-model scoring.

This helper keeps the loaded model, dtype, reward head and scored token indices.
It is opt-in after comparison with a complete native forward. Each call owns a
fresh cache; cached tensors are never mutated across candidate minibatches.
"""
from __future__ import annotations

from contextlib import contextmanager


def common_prefix(rows):
    if not rows:
        return []
    end = min(map(len, rows))
    first = rows[0]
    for row in rows[1:]:
        for i in range(end):
            if row[i] != first[i]:
                end = i
                break
    # Leave at least one uncached token for every sequence.
    return first[:max(0, min(end, min(map(len, rows))-1))]


@contextmanager
def cached_prefix_forward(model, prefix_ids):
    """Temporarily replace a native base-model forward with prefix reuse.

    The caller supplies a token prefix shared by all inputs in the context.
    Only uncached, right-padded, inference-time calls are accepted. Per-call
    masks remain the original complete masks, and cache positions are explicit.
    """
    if len(prefix_ids) < 8:
        yield {'prefix_tokens': 0, 'prefix_prefill_seconds': 0.0}
        return
    import time
    import torch
    from transformers.cache_utils import DynamicCache
    from transformers.modeling_outputs import BaseModelOutputWithPast

    device = next(model.parameters()).device
    prefix = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    original = model.forward
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        prompt = original(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                          use_cache=True, return_dict=True)
    torch.cuda.synchronize()
    profile = {'prefix_tokens': len(prefix_ids),
               'prefix_prefill_seconds': time.perf_counter()-start}
    template = prompt.past_key_values.to_legacy_cache()
    prefix_hidden = prompt.last_hidden_state
    size = len(prefix_ids)

    def forward(*args, **kwargs):
        if args:
            raise ValueError('Prefix reuse requires keyword input_ids')
        ids = kwargs.pop('input_ids')
        if kwargs.get('past_key_values') is not None or kwargs.get('use_cache'):
            raise ValueError('Prefix reuse requires a fresh uncached scoring call')
        if kwargs.get('output_hidden_states') or kwargs.get('output_attentions'):
            raise ValueError('Prefix reuse only returns final hidden states')
        if ids.shape[1] <= size:
            raise ValueError('Prefix consumes the entire input')
        # Inputs have already been checked as exact-prefix rows by the caller.
        batch = ids.shape[0]
        cache = DynamicCache.from_legacy_cache(tuple(
            (key.expand(batch, -1, -1, -1).contiguous(),
             value.expand(batch, -1, -1, -1).contiguous())
            for key, value in template))
        kwargs['past_key_values'] = cache
        kwargs['cache_position'] = torch.arange(size, ids.shape[1], device=device)
        if 'position_ids' in kwargs and kwargs['position_ids'] is not None:
            kwargs['position_ids'] = kwargs['position_ids'][:, size:]
        kwargs['return_dict'] = True
        output = original(input_ids=ids[:, size:], **kwargs)
        hidden = torch.cat((prefix_hidden.expand(batch, -1, -1), output.last_hidden_state), dim=1)
        return BaseModelOutputWithPast(last_hidden_state=hidden)

    model.forward = forward
    try:
        yield profile
    finally:
        model.forward = original

