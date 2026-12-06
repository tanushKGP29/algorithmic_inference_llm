"""Engine registry: one place that maps a variant name to a fresh engine for a judge-style context."""
from __future__ import annotations

from typing import Any

from engine.baseline import BaselineEngine
from engine.oracle import HFStepper

VARIANTS = ("baseline",)


def build_engine(context: Any, variant: str):
    """`context` has .target, .device, .eos_id, .max_active (judge Context)."""
    if variant == "baseline":
        # full logits per chunk, exactly like the oracle's default
        return BaselineEngine(lambda: HFStepper(context.target, context.device, full_logits=True),
                              max_active=context.max_active)
    raise ValueError(f"unknown variant {variant!r}; known: {VARIANTS}")
