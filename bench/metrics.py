"""Metrics exactly as evaluation.md defines them, computed from results/practice.json.

    python -m bench.metrics results/practice.json

Per trial: exact-request fraction, makespan, p95 TTFT (all requests), and for Pressure the p95 of the
designated steady streams' worst inter-token gaps. Across the 3 trials: median of each timing metric,
lowest exact fraction (the judge takes the worst run). Steady streams come from the inputs file.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median


def nearest_rank_p95(values: list[float]) -> float:
    s = sorted(values)
    return s[math.ceil(0.95 * len(s)) - 1]


def trial_metrics(trial: dict, steady_ids: set[str] = frozenset(), reference: dict | None = None) -> dict:
    commits, sched = trial["commit_ms"], trial["scheduled_arrival_ms"]
    out = {
        "p95_ttft_ms": nearest_rank_p95([commits[r][0] - sched[r] for r in commits]),
        "makespan_ms": max(c[-1] for c in commits.values()) - min(sched.values()),
        "peak_allocated_mib": trial["peak_allocated_mib"],
    }
    if steady_ids:
        gaps = [max(b - a for a, b in zip(commits[r], commits[r][1:])) for r in steady_ids]
        out["p95_worst_gap_ms"] = nearest_rank_p95(gaps)
    if reference is not None:
        out["exact_fraction"] = sum(trial["token_ids"].get(r) == ref for r, ref in reference.items()) / len(reference)
    return out


def summarize(practice: dict, inputs: dict, reference: dict | None = None) -> dict:
    """{workload: {variant: {metric: value}}}; reference = {workload: {rid: tokens}} (defaults to the
    first baseline trial of that workload)."""
    table: dict = {}
    for workload, variants in practice["workloads"].items():
        steady = {r["request_id"] for r in inputs[workload] if r.get("steady")}
        ref = (reference or {}).get(workload)
        if ref is None and "baseline" in variants:
            ref = variants["baseline"]["trials"][0]["token_ids"]
        table[workload] = {}
        for variant, data in variants.items():
            per_trial = [trial_metrics(t, steady, ref) for t in data["trials"]]
            row = {k: median(m[k] for m in per_trial) for k in per_trial[0] if k != "exact_fraction"}
            if ref is not None:
                row["exact_fraction_min"] = min(m["exact_fraction"] for m in per_trial)
            row["trials"] = len(per_trial)
            table[workload][variant] = row
    return table


def format_table(table: dict) -> str:
    cols = ["exact_fraction_min", "makespan_ms", "p95_ttft_ms", "p95_worst_gap_ms", "peak_allocated_mib", "trials"]
    lines = []
    for workload, rows in table.items():
        lines.append(f"\n{workload}")
        lines.append(f"  {'variant':<10}" + "".join(f"{c:>20}" for c in cols))
        for variant, row in rows.items():
            cells = []
            for c in cols:
                v = row.get(c)
                cells.append(f"{'-':>20}" if v is None else f"{v:>20.3f}" if isinstance(v, float) else f"{v:>20}")
            lines.append(f"  {variant:<10}" + "".join(cells))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("practice", type=Path, nargs="?", default=Path("results/practice.json"))
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--reference", type=Path, default=Path("results/oracle-public.json"),
                        help="oracle tokens; falls back to the first baseline trial if missing")
    args = parser.parse_args()
    practice = json.loads(args.practice.read_text(encoding="utf-8"))
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    reference = (json.loads(args.reference.read_text(encoding="utf-8"))["token_ids"]
                 if args.reference.is_file() else None)
    print(format_table(summarize(practice, inputs, reference)))


if __name__ == "__main__":
    main()
