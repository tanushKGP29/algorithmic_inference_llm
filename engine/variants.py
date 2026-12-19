"""Engine registry: one place that maps a variant name to a fresh engine for a judge-style context.

`baseline`  — reference engine (engine/baseline.py), the report's comparison point.
`optimized` — what submission.make_engine(ctx, "optimized") returns; scored by the judge.
`ablation`  — the optimized engine with lockstep passes disabled: same schedule, one forward per item.

Fallback: pointing `optimized` at `_reference` restores an exact engine at baseline speed.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

from engine.baseline import BaselineEngine
from engine.lockstep import LockstepRunner
from engine.optimized import OptimizedEngine
from engine.oracle import HFStepper

VARIANTS = ("baseline", "optimized", "ablation")


def _reference(context: Any) -> BaselineEngine:
    # full logits per chunk, exactly like the oracle's default
    return BaselineEngine(lambda: HFStepper(context.target, context.device, full_logits=True),
                          max_active=context.max_active)


def _optimized(context: Any, lockstep: bool) -> OptimizedEngine:
    return OptimizedEngine(LockstepRunner(context.target, context.device), max_active=context.max_active,
                           lockstep=lockstep)


_BUILDERS: dict[str, Callable[[Any], Any]] = {
    "baseline": _reference,
    "optimized": lambda context: _optimized(context, lockstep=True),
    "ablation": lambda context: _optimized(context, lockstep=False),
}


def build_engine(context: Any, variant: str):
    """`context` has .target, .device, .eos_id, .max_active (judge Context). Always a fresh engine."""
    try:
        builder = _BUILDERS[variant]
    except KeyError:
        raise ValueError(f"unknown variant {variant!r}; known: {VARIANTS}") from None
    return builder(context)


def make_context(model: Any, device: str = "cuda", max_active: int = 8) -> SimpleNamespace:
    """A judge-style context for local drivers."""
    eos = model.config.eos_token_id
    return SimpleNamespace(target=model, device=device, eos_id=int(eos[0] if isinstance(eos, list) else eos),
                           max_active=max_active)


def engine_factory(context: Any, variant: str) -> Callable[[], Any]:
    """`baseline` from the registry; `optimized`/`ablation` through submission.make_engine, so local
    experiments measure exactly the submitted adapter."""
    if variant == "baseline":
        return lambda: build_engine(context, "baseline")
    import submission

    return lambda: submission.make_engine(context, variant)
