"""Judge adapter: `make_engine(context, variant)` for variant "optimized" or "ablation".

Engines live in engine/ (see engine/variants.py for what each variant is).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

# Make `engine` importable however the judge loads this file.
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.variants import build_engine  # noqa: E402

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


SUBMITTED_VARIANTS = ("optimized", "ablation")


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Return a fresh engine (empty queue, KV state and prefix cache) on every call."""
    if variant not in SUBMITTED_VARIANTS:
        raise ValueError(f"variant must be one of {SUBMITTED_VARIANTS}, got {variant!r}")
    return build_engine(context, variant)
