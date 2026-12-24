"""One-shot T4 session: everything in one command, saving after each stage.

    python -m bench.run_all                  # all stages
    python -m bench.run_all --stages practice   # only some stages (comma-separated)
    python -m bench.run_all --variants baseline # only some variants in check and practice

Stages (the target model is loaded once):
  1. tests     unit tests (fake model, simulated clock, torch tie-break on CUDA)
  2. canary    official Qwen canary (public-oracle.json, bench/canary.py): both oracle modes, every variant
               alone, and optimized sharing passes with the public Burst requests must give its 4 tokens
  3. oracle    reference tokens for all 24 public requests. If results/oracle-public.json exists the new
               tokens are compared with it and written to results/oracle-rerun.json (the committed
               reference is never overwritten); otherwise they become results/oracle-public.json.
  4. probe     forward timings and bitwise exactness of lockstep passes (bench/probe.py); also
               re-derives the public oracle tokens, so it can replace the oracle stage
  5. check     untimed exactness + contract for optimized and ablation (two release patterns), on the
               public requests and, after a probe, on its 24 stress requests. The baseline's exactness
               is covered by the practice table.
  6. edge      optimized engine on adversarial traces (bench/edge.py): 1-token prompts, chunk boundaries,
               24 at once, near-matching prefixes, irregular arrivals, random traces -> results/edge.json
  7. practice  timed experiment: 3 variants x 2 workloads x 3 trials -> results/practice.json
               (resumes: variants already complete in that file are kept)

Progress is appended to results/run_all.log and stage outcomes to results/run_all-status.json,
so a Colab disconnect or quota cut loses at most the stage that was running.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

STAGES = ("tests", "canary", "oracle", "probe", "check", "edge", "practice")
VARIANTS = ("baseline", "optimized", "ablation")
TEST_MODULES = ("tests.test_oracle", "tests.test_baseline", "tests.test_driver", "tests.test_submission",
                "tests.test_optimized", "tests.test_edge", "tests.test_canary")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", default=",".join(STAGES))
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    args = parser.parse_args()
    variants = args.variants.split(",")
    if set(variants) - set(VARIANTS):
        parser.error(f"unknown variants in {variants}; choose from {VARIANTS}")
    stages = args.stages.split(",")
    unknown = set(stages) - set(STAGES)
    if unknown:
        parser.error(f"unknown stages {sorted(unknown)}; choose from {STAGES}")

    args.results.mkdir(parents=True, exist_ok=True)
    log_path = args.results / "run_all.log"
    status_path = args.results / "run_all-status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(msg + "\n")

    def record(stage: str, outcome: str, seconds: float) -> None:
        status[stage] = {"outcome": outcome, "seconds": round(seconds, 1),
                         "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        from engine.oracle import write_json
        write_json(status_path, status)
        log(f"### {stage}: {outcome} ({seconds:.0f} s)")

    log(f"\n##### run_all {datetime.now(timezone.utc).isoformat(timespec='seconds')} stages={stages}")
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    reference_path = args.results / "oracle-public.json"
    all_ok = True

    if "tests" in stages:
        t0 = time.time()
        ok = True
        for module in TEST_MODULES:
            proc = subprocess.run([sys.executable, "-m", module], capture_output=True, text=True)
            for line in (proc.stdout + proc.stderr).strip().splitlines():
                log(f"   {line}")
            ok &= proc.returncode == 0
        record("tests", "pass" if ok else "FAIL", time.time() - t0)
        all_ok &= ok
        if not ok:
            log("Unit tests failed; fix them before spending GPU time on later stages.")
            raise SystemExit(1)

    if set(stages) == {"tests"}:
        return

    from engine.oracle import load_target, oracle_document, run_oracle, write_json
    from engine.variants import make_context

    t0 = time.time()
    ctx = make_context(load_target("cuda"), "cuda")
    log(f"model loaded in {time.time() - t0:.0f} s")

    if "canary" in stages:
        from bench.canary import run_canary

        t0 = time.time()
        ok = run_canary(ctx, inputs, log=log)
        record("canary", "all paths give the official tokens" if ok else "MISMATCH with the official canary (see above)",
               time.time() - t0)
        all_ok &= ok

    if "oracle" in stages:
        t0 = time.time()
        tokens = run_oracle(ctx.target, inputs, "cuda", full_logits=True, log=lambda m: log(f"   {m}"))
        doc = oracle_document(tokens, "cuda", True, str(args.inputs))
        if reference_path.is_file():
            committed = json.loads(reference_path.read_text(encoding="utf-8"))["token_ids"]
            write_json(args.results / "oracle-rerun.json", doc)
            diffs = [f"{f}/{r}" for f in committed for r in committed[f] if committed[f][r] != tokens[f].get(r)]
            outcome = "reproduced committed reference" if not diffs else f"DIFFERS from committed reference: {diffs}"
            all_ok &= not diffs
        else:
            write_json(reference_path, doc)
            outcome = f"wrote {reference_path}"
        record("oracle", outcome, time.time() - t0)

    reference = json.loads(reference_path.read_text(encoding="utf-8"))["token_ids"]

    check_inputs, check_reference = dict(inputs), dict(reference)
    if "probe" in stages:
        from bench.probe import run_probe

        t0 = time.time()
        probe = run_probe(ctx.target, inputs, reference, args.results / "probe.json", configs=(),
                          log=lambda m: log(f"   {m}"))
        record("probe", "oracle reproduced, lockstep exact" if probe["ok"]
               else "ORACLE DIFFERS or LOCKSTEP FLIPS TOKENS (see above)", time.time() - t0)
        all_ok &= probe["ok"]
        check_inputs["stress"] = probe["stress"]
        check_reference["stress"] = probe["stress_tokens"]

    if "check" in stages:
        from engine.check import check_engine
        from engine.variants import engine_factory

        t0 = time.time()
        results = {v: check_engine(engine_factory(ctx, v), check_inputs, check_reference, v, log=lambda m: log(f"   {m}"))
                   for v in variants if v != "baseline"}
        record("check", "all exact" if all(results.values())
               else f"INEXACT: {[v for v, ok in results.items() if not ok]}", time.time() - t0)
        all_ok &= all(results.values())

    if "edge" in stages:
        from bench.edge import build_traces, model_oracle, run_edge
        from bench.run_practice import code_fingerprint, environment
        from engine.variants import engine_factory

        t0 = time.time()
        header = {"environment": environment(), "code_fingerprint": code_fingerprint()}
        edge = run_edge(engine_factory(ctx, "optimized"), model_oracle(ctx.target, "cuda"), build_traces(inputs),
                        timed=True, log=lambda m: log(f"   {m}"), eos=ctx.eos_id,
                        save=lambda r: write_json(args.results / "edge.json", {**header, **r}))
        record("edge", "INEXACT (see above)" if not edge["exact"] else "all exact, logits bitwise equal"
               if edge["bitwise"] else "tokens exact, but SOME LOGITS DIFFER (see above)", time.time() - t0)
        all_ok &= edge["exact"] and edge["bitwise"]

    if "practice" in stages:
        from bench.metrics import format_table, summarize
        from bench.run_practice import run_experiment

        t0 = time.time()
        out = args.results / "practice.json"
        practice = run_experiment(ctx, inputs, out, variants, trials=args.trials, resume=True, log=lambda m: log(f"   {m}"))
        table = format_table(summarize(practice, inputs, reference))
        for line in table.splitlines():
            log(line)
        record("practice", f"wrote {out}", time.time() - t0)

    log("ALL STAGES OK" if all_ok else "SOME STAGES NEED ATTENTION (see above)")


if __name__ == "__main__":
    main()
