"""Untimed contract + exactness check for any engine variant.

Runs an engine step by step (no clock), enforcing the streaming contract on every emit:
known request id, Python int token, at most 8 commits per request per step, never more than
`output_tokens`, and every request complete at the end. Then compares tokens with a reference.

T4 usage (compares against the committed oracle tokens):
    python -m engine.check --variant baseline
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

MAX_COMMITS_PER_STEP = 8


class ContractError(AssertionError):
    pass


def run_untimed(engine: Any, releases: Iterable[list[dict]], max_steps: int = 1_000_000) -> dict[str, list[int]]:
    """`releases[i]` is the arrivals list passed to step i; afterwards steps get [] until done."""
    releases = list(releases)
    budgets: dict[str, int] = {}
    out: dict[str, list[int]] = {}
    per_step: Counter[str] = Counter()

    def emit(rid: Any, token: Any) -> None:
        if rid not in budgets:
            raise ContractError(f"emit for unknown request {rid!r}")
        if type(token) is not int:
            raise ContractError(f"{rid}: token {token!r} is {type(token).__name__}, not int")
        per_step[rid] += 1
        if per_step[rid] > MAX_COMMITS_PER_STEP:
            raise ContractError(f"{rid}: more than {MAX_COMMITS_PER_STEP} commits in one step")
        out[rid].append(token)
        if len(out[rid]) > budgets[rid]:
            raise ContractError(f"{rid}: emitted more than {budgets[rid]} tokens")

    for i in range(max_steps):
        arrivals = releases[i] if i < len(releases) else []
        for a in arrivals:
            budgets[a["request_id"]] = a["output_tokens"]
            out[a["request_id"]] = []
        per_step.clear()
        engine.step([dict(request_id=a["request_id"], arrival_ms=a["arrival_ms"], prompt_ids=list(a["prompt_ids"]),
                          output_tokens=a["output_tokens"]) for a in arrivals], emit)
        if i >= len(releases) - 1 and all(len(out[r]) == budgets[r] for r in budgets):
            return out
    raise ContractError(f"not finished after {max_steps} steps: "
                        f"{ {r: (len(out[r]), budgets[r]) for r in budgets if len(out[r]) != budgets[r]} }")


def compare(got: dict[str, list[int]], want: dict[str, list[int]]) -> list[str]:
    """Human-readable mismatches, each with the first differing position."""
    problems = []
    for rid, ref in want.items():
        tokens = got.get(rid)
        if tokens == ref:
            continue
        if tokens is None:
            problems.append(f"{rid}: missing")
            continue
        pos = next((i for i, (x, y) in enumerate(zip(tokens, ref)) if x != y), min(len(tokens), len(ref)))
        problems.append(f"{rid}: first difference at output position {pos} "
                        f"(got {tokens[pos:pos + 3]}, want {ref[pos:pos + 3]}; lengths {len(tokens)}/{len(ref)})")
    return problems


def check_engine(make_engine: Callable[[], Any], workloads: dict, reference: dict, label: str,
                 log: Callable[[str], None] = print) -> bool:
    """Exactness + contract for every workload under two release patterns: everything at once
    (exercises the >8 queue) and one request per step. True when all requests are exact."""
    ok = True
    for family, requests in workloads.items():
        for pattern, releases in (("all-at-once", [requests]), ("one-per-step", [[r] for r in requests])):
            engine = make_engine()
            try:
                got = run_untimed(engine, releases)
            except ContractError as exc:
                log(f"{label} {family} {pattern}: CONTRACT VIOLATION {exc}")
                ok = False
                continue
            problems = compare(got, reference[family])
            stats = dict(getattr(engine, "stats", {}) or {})
            log(f"{label} {family} {pattern}: {len(requests) - len(problems)}/{len(requests)} exact  {stats}")
            for p in problems:
                log(f"    {p}")
            ok &= not problems
    return ok


def main() -> None:
    from engine.oracle import load_target
    from engine.variants import VARIANTS, engine_factory, make_context

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="baseline", choices=VARIANTS)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--reference", type=Path, default=Path("results/oracle-public.json"))
    args = parser.parse_args()

    ctx = make_context(load_target("cuda"), "cuda")
    workloads = json.loads(args.inputs.read_text(encoding="utf-8"))
    reference = json.loads(args.reference.read_text(encoding="utf-8"))["token_ids"]
    ok = check_engine(engine_factory(ctx, args.variant), workloads, reference, args.variant)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
