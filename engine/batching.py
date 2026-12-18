"""Batched decode primitive: several requests with different KV lengths in one forward.

Each request is prefilled alone into its own DynamicCache. `stack_caches` left-pads those caches to a
common length and concatenates them; `BatchState.decode` then feeds one token per row. Padding is
hidden by the attention mask, and explicit position_ids keep every row at its true position.
"""
from __future__ import annotations

from typing import Any, Sequence


def greedy_tokens(logits: Any) -> list[int]:
    """Row-wise argmax of a (B, V) tensor, lowest ID on ties, compared in the logits' own dtype."""
    import torch

    best = logits.amax(dim=-1, keepdim=True)
    ids = torch.arange(logits.shape[-1], device=logits.device)
    return torch.where(logits == best, ids, logits.shape[-1]).amin(dim=-1).tolist()


class BatchState:
    """KV cache, mask and positions of B requests decoding together."""

    def __init__(self, cache: Any, mask: Any, positions: Any):
        self.cache, self.mask, self.positions = cache, mask, positions

    def decode(self, model: Any, tokens: Sequence[int]) -> Any:
        """Append one token per row; returns (B, V) next-token logits."""
        import torch

        ids = torch.tensor(tokens, dtype=torch.long, device=self.mask.device).unsqueeze(1)
        self.mask = torch.cat([self.mask, self.mask.new_ones(len(tokens), 1)], dim=1)
        with torch.inference_mode():
            out = model(input_ids=ids, attention_mask=self.mask, position_ids=self.positions,
                        past_key_values=self.cache, use_cache=True)
        self.positions = self.positions + 1
        return out.logits[:, -1]


def stack_caches(caches: Sequence[Any]) -> BatchState:
    """Combine single-request DynamicCaches (copies; the inputs stay usable)."""
    import torch
    import torch.nn.functional as F
    from transformers import DynamicCache

    lengths = [c.get_seq_length() for c in caches]
    longest = max(lengths)
    layers = []
    for i in range(len(caches[0].layers)):
        layers.append(tuple(
            torch.cat([F.pad(getattr(c.layers[i], part), (0, 0, longest - n, 0))
                       for c, n in zip(caches, lengths)])
            for part in ("keys", "values")))
    device = layers[0][0].device
    mask = torch.zeros(len(caches), longest, dtype=torch.long, device=device)
    for row, n in enumerate(lengths):
        mask[row, longest - n:] = 1
    return BatchState(DynamicCache(layers), mask, torch.tensor(lengths, device=device).unsqueeze(1))
