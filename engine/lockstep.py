"""Lockstep forward: many requests in one pass, with the oracle's arithmetic for each of them.

A Transformers forward on the T4 spends ~41 ms launching work and the GPU is busy for ~19 ms of it
(results/t4-2026-12-18.log), so one forward per request wastes most of the GPU. A normal batched forward
fixes that but multiplies matrices of a different shape, which changes FP16 rounding and flipped a token.

Lockstep walks the layers once for all items (decode tokens and prefill chunks alike):
  * element-wise operations (rotary, activation, scaling, residuals) run once on all items joined along
    the sequence dimension; each element's result does not depend on its neighbours;
  * operations whose rounding depends on tensor shape (linear layers, attention, the mean inside RMSNorm)
    run once per item on the same shapes as a forward of that item alone.
`engine/oracle.py` stays the judge of this claim: bench/probe.py compares logits bit for bit on the T4.

KV tensors are never modified in place (every update concatenates into a new tensor), so a state can be
snapshotted or shared by copying references.
"""
from __future__ import annotations

from typing import Any, Sequence

from engine.batching import greedy_tokens


class KVState:
    """One request's cache: per-layer (key, value) tensors and the number of cached tokens."""

    __slots__ = ("layers", "length")

    def __init__(self, layers: list | None = None, length: int = 0):
        self.layers, self.length = layers, length

    def fork(self) -> "KVState":
        return KVState(None if self.layers is None else list(self.layers), self.length)


class LockstepRunner:
    """`run(items)` with items = [(state, token_ids, want_token)] returns one token (or None) per item."""

    def __init__(self, model: Any, device: str):
        from transformers.masking_utils import create_causal_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        self.model, self.device = model, device
        self.config = model.config
        self._mask = create_causal_mask
        self._attention = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        if set(self.config.layer_types) != {"full_attention"}:
            raise ValueError("only full attention layers are supported")

    def new_state(self) -> KVState:
        return KVState()

    def run(self, items: Sequence[tuple[KVState, Sequence[int], bool]]) -> list[int | None]:
        import torch

        logits = self.forward(items)
        wanted = [row for row in logits if row is not None]
        tokens = iter(greedy_tokens(torch.stack(wanted)) if wanted else [])
        return [None if row is None else next(tokens) for row in logits]

    def forward(self, items: Sequence[tuple[KVState, Sequence[int], bool]]) -> list[Any]:
        import torch

        with torch.inference_mode():
            return self._forward(items)

    def _forward(self, items: Sequence[tuple[KVState, Sequence[int], bool]]) -> list[Any]:
        import torch
        import torch.nn.functional as F
        from transformers import DynamicCache

        core = self.model.model
        sizes = [len(ids) for _, ids, _ in items]
        flat = [t for _, ids, _ in items for t in ids]
        positions = [p for (state, ids, _) in items for p in range(state.length, state.length + len(ids))]
        both = torch.tensor([flat, positions], dtype=torch.long, device=self.device)
        x = core.embed_tokens(both[:1])                          # (1, all tokens, hidden)
        cos, sin = core.rotary_emb(x, position_ids=both[1:])
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        dtype, total = x.dtype, len(flat)

        masks = []
        for (state, ids, _), part in zip(items, x.split(sizes, dim=1)):
            if len(ids) == 1:
                masks.append(None)                               # one query attends to everything
                continue
            past = DynamicCache([state.layers[0]]) if state.layers else None
            masks.append(self._mask(config=self.config, inputs_embeds=part, attention_mask=None,
                                    past_key_values=past))

        def per_item(layer: Any, joined: Any) -> Any:
            weight, bias = layer.weight, layer.bias
            return torch.cat([F.linear(part, weight, bias) for part in joined.split(sizes, dim=1)], dim=1)

        def norm(layer: Any, joined: Any) -> Any:
            full = joined.to(torch.float32)
            variance = torch.cat([p.mean(-1, keepdim=True) for p in full.pow(2).split(sizes, dim=1)], dim=1)
            return layer.weight * (full * torch.rsqrt(variance + layer.variance_epsilon)).to(dtype)

        def rotate(t: Any) -> Any:
            half = t.shape[-1] // 2
            return t * cos + torch.cat((-t[..., half:], t[..., :half]), dim=-1) * sin

        new_layers: list[list] = [[] for _ in items]
        for i, layer in enumerate(core.layers):
            attn = layer.self_attn
            h = norm(layer.input_layernorm, x)
            shape = (1, total, -1, attn.head_dim)
            q = rotate(per_item(attn.q_proj, h).view(shape).transpose(1, 2)).split(sizes, dim=2)
            k = rotate(per_item(attn.k_proj, h).view(shape).transpose(1, 2)).split(sizes, dim=2)
            v = per_item(attn.v_proj, h).view(shape).transpose(1, 2).split(sizes, dim=2)
            outputs = []
            for j, (state, _, _) in enumerate(items):
                # torch.cat also for the first chunk: new storage, so nothing keeps the joined tensor alive
                old = state.layers[i] if state.layers else (k[j][:, :, :0], v[j][:, :, :0])
                key, value = torch.cat([old[0], k[j]], dim=-2), torch.cat([old[1], v[j]], dim=-2)
                new_layers[j].append((key, value))
                out, _ = self._attention(attn, q[j], key, value, masks[j], dropout=0.0, scaling=attn.scaling,
                                         sliding_window=attn.sliding_window)
                out = out.reshape(1, sizes[j], -1).contiguous()
                outputs.append(F.linear(out, attn.o_proj.weight, attn.o_proj.bias))
            x = x + torch.cat(outputs, dim=1)
            h = norm(layer.post_attention_layernorm, x)
            mlp = layer.mlp
            h = mlp.act_fn(per_item(mlp.gate_proj, h)) * per_item(mlp.up_proj, h)
            x = x + per_item(mlp.down_proj, h)

        for (state, ids, _), layers in zip(items, new_layers):
            state.layers, state.length = layers, state.length + len(ids)
        if not any(want for _, _, want in items):
            return [None] * len(items)
        # the oracle computes logits for every position of a chunk, so lm_head sees the same shape here
        head = self.model.lm_head
        return [F.linear(part, head.weight, head.bias)[0, -1] if want else None
                for (_, _, want), part in zip(items, norm(core.norm, x).split(sizes, dim=1))]
