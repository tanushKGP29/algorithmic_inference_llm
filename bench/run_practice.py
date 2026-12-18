"""Run the public practice experiment on a Colab T4 and write results/practice.json.

    python -m bench.run_practice                       # baseline, optimized, ablation x burst, pressure x 3
    python -m bench.run_practice --variants baseline --resume

Per workload and variant: warm up (32x token 17 and 160x token 21, 3 tokens each, at t=0), then three
timed replays, each with a fresh engine, `torch.cuda.reset_peak_memory_stats()` before the replay and
`max_memory_allocated() / 2**20` after it. `baseline` is our reference engine (engine/baseline.py);
`optimized` and `ablation` come from submission.make_engine, i.e. exactly the submitted adapter.
The JSON is rewritten after every variant; `--resume` keeps variants that already have
all trials, but only if the environment and the engine/driver code are unchanged since they ran.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from bench.driver import replay
from bench.metrics import format_table, summarize
from engine.oracle import TARGET_REVISION, write_json

WARMUP = [
    dict(request_id="warmup-0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
    dict(request_id="warmup-1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3),
]
VARIANTS = ("baseline", "optimized", "ablation")
WORKLOADS = ("burst", "pressure")


def run_variant(make_engine: Callable[[], Any], requests: list[dict], trials: int) -> dict:
    import torch

    replay(make_engine(), WARMUP)  # untimed warmup, result discarded
    torch.cuda.synchronize()
    out: dict = {"trials": [], "diagnostics": []}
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


def code_fingerprint() -> str:
    """Hash of the code that determines results, so --resume never mixes trials of different engines."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted([*root.glob("engine/*.py"), root / "submission.py", root / "bench" / "driver.py",
                        root / "bench" / "run_practice.py"]):
        digest.update(path.name.encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def environment() -> dict:
    import torch
    import transformers

    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "transformers": transformers.__version__, "target_revision": TARGET_REVISION}


def run_experiment(ctx: Any, inputs: dict, out: Path, variants=VARIANTS, workloads=WORKLOADS, trials: int = 3,
                   resume: bool = False, log: Callable[[str], None] = print) -> dict:
    from engine.variants import engine_factory

    practice = {"environment": environment(), "code_fingerprint": code_fingerprint(), "workloads": {}}
    if resume and out.is_file():
        previous = json.loads(out.read_text(encoding="utf-8"))
        if all(previous.get(k) == practice[k] for k in ("environment", "code_fingerprint")):
            practice["workloads"] = previous.get("workloads", {})
        else:
            log("   (existing results come from a different environment or older code; starting over)")
    for workload in workloads:
        done = practice["workloads"].setdefault(workload, {})
        for variant in variants:
            if len(done.get(variant, {}).get("trials", [])) >= trials:
                log(f"== {workload} / {variant}: already complete, kept")
                continue
            log(f"== {workload} / {variant}")
            try:
                done[variant] = run_variant(engine_factory(ctx, variant), inputs[workload], trials)
            except NotImplementedError as exc:
                log(f"   skipped: {exc}")
                continue
            write_json(out, practice)
            for d in done[variant]["diagnostics"]:
                log(f"   wall {d['wall_ms']:.0f} ms, steps {d['steps']}, trigger {d['trigger_ms']}")
    return practice


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--workloads", default=",".join(WORKLOADS))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="keep variants already complete in --out")
    parser.add_argument("--reference", type=Path, default=Path("results/oracle-public.json"))
    args = parser.parse_args()

    from engine.oracle import load_target
    from engine.variants import make_context

    ctx = make_context(load_target("cuda"), "cuda")
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    practice = run_experiment(ctx, inputs, args.out, args.variants.split(","), args.workloads.split(","),
                              args.trials, args.resume)
    reference = (json.loads(args.reference.read_text(encoding="utf-8"))["token_ids"]
                 if args.reference.is_file() else None)
    print(format_table(summarize(practice, inputs, reference)))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
