"""Run the public practice experiment on a Colab T4 and write results/practice.json.

    python -m bench.run_practice                       # baseline, optimized, ablation x burst, pressure x 3
    python -m bench.run_practice --variants baseline   # while optimized/ablation are not implemented

Per workload and variant: warm up (32x token 17 and 160x token 21, 3 tokens each, at t=0), then three
timed replays, each with a fresh engine, `torch.cuda.reset_peak_memory_stats()` before the replay and
`max_memory_allocated() / 2**20` after it. `baseline` is our reference engine (engine/baseline.py);
`optimized` and `ablation` come from submission.make_engine, i.e. exactly the submitted adapter.
The JSON is rewritten after every variant, so a Colab disconnect keeps finished work.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from bench.driver import replay
from bench.metrics import format_table, summarize

WARMUP = [
    dict(request_id="warmup-0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
    dict(request_id="warmup-1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3),
]
VARIANTS = ("baseline", "optimized", "ablation")
WORKLOADS = ("burst", "pressure")


def engine_factory(ctx: Any, variant: str) -> Callable[[], Any]:
    if variant == "baseline":
        from engine.variants import build_engine
        return lambda: build_engine(ctx, "baseline")
    import submission
    return lambda: submission.make_engine(ctx, variant)


def run_variant(make_engine: Callable[[], Any], requests: list[dict], trials: int) -> dict:
    import torch

    replay(make_engine(), WARMUP)  # untimed warmup, result discarded
    torch.cuda.synchronize()
    out = {"trials": [], "diagnostics": []}
    for _ in range(trials):
        gc.collect()
        engine = make_engine()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        res = replay(engine, requests)
        torch.cuda.synchronize()
        out["trials"].append({
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "token_ids": res.token_ids,
            "scheduled_arrival_ms": res.scheduled_arrival_ms,
            "commit_ms": res.commit_ms,
        })
        out["diagnostics"].append({
            "trigger_ms": res.trigger_ms, "steps": res.steps, "idle_waits": res.idle_waits,
            "wall_ms": res.wall_ms, "delivered_order": res.delivered_order,
            "engine_stats": dict(getattr(engine, "stats", {}) or {}),
        })
        del engine
    return out


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--workloads", default=",".join(WORKLOADS))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--reference", type=Path, default=Path("results/oracle-public.json"))
    args = parser.parse_args()

    import torch
    import transformers

    from engine.oracle import TARGET_REVISION, load_target

    model = load_target("cuda")
    eos = model.config.eos_token_id
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=int(eos[0] if isinstance(eos, list) else eos),
                          max_active=8)
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    practice = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION,
        },
        "workloads": {},
    }
    for workload in args.workloads.split(","):
        practice["workloads"][workload] = {}
        for variant in args.variants.split(","):
            print(f"== {workload} / {variant}", flush=True)
            try:
                practice["workloads"][workload][variant] = run_variant(
                    engine_factory(ctx, variant), inputs[workload], args.trials)
            except NotImplementedError as exc:
                print(f"   skipped: {exc}", flush=True)
                continue
            write_json(args.out, practice)
            for d in practice["workloads"][workload][variant]["diagnostics"]:
                print(f"   wall {d['wall_ms']:.0f} ms, steps {d['steps']}, trigger {d['trigger_ms']}", flush=True)

    reference = (json.loads(args.reference.read_text(encoding="utf-8"))["token_ids"]
                 if args.reference.is_file() else None)
    print(format_table(summarize(practice, inputs, reference)))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
