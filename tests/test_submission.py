"""Adapter checks without model weights (needs torch). Run with `python -m tests.test_submission`."""
from __future__ import annotations

from types import SimpleNamespace

import submission


def _ctx():
    config = SimpleNamespace(layer_types=["full_attention"], _attn_implementation="sdpa")
    return SimpleNamespace(target=SimpleNamespace(config=config), device="cpu", eos_id=0, max_active=8)


def test_both_variants_build_fresh_engines():
    ctx = _ctx()
    for variant in ("optimized", "ablation"):
        a, b = submission.make_engine(ctx, variant), submission.make_engine(ctx, variant)
        assert a is not b and callable(a.step)
        a.step([], lambda rid, tok: None)  # empty step with no work must be a no-op


def test_rejects_unknown_variant():
    for bad in ("baseline", "", "OPTIMIZED"):
        try:
            submission.make_engine(_ctx(), bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted variant {bad!r}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
