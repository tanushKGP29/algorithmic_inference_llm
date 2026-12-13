"""Timed replay of one workload against one engine, following the practice protocol
(problem-statement.md, "Run your practice experiment"). No torch here: the clock and sleep are
injectable so the release/trigger logic is testable with a simulated clock.

* Before each step, every due arrival is passed in scheduled-time order (ties: fixture order).
* Each commit is timestamped inside the emit callback (ms since replay start).
* If no delivered request has work left, sleep until the next release.
* Stop after the step that completes every request's token budget.
* Pressure mode (any request has `steady: true`): steady requests are released at their own
  `arrival_ms`; all other requests are held. The trigger is the first instant any steady stream
  commits its 4th token; held requests are then scheduled at trigger + their `arrival_ms`.
* The engine sees only request_id, arrival_ms (the scheduled replay time), prompt_ids, output_tokens.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

MAX_COMMITS_PER_STEP = 8
TRIGGER_TOKEN = 4
TIME_LIMIT_MS = 90_000.0


class ContractViolation(AssertionError):
    pass


class ReplayTimeout(RuntimeError):
    pass


@dataclass
class ReplayResult:
    token_ids: dict[str, list[int]]
    scheduled_arrival_ms: dict[str, float]
    commit_ms: dict[str, list[float]]
    trigger_ms: float | None = None
    steps: int = 0
    idle_waits: int = 0
    wall_ms: float = 0.0
    delivered_order: list[str] = field(default_factory=list)


def replay(engine: Any, requests: list[dict], *, clock: Callable[[], float] = time.perf_counter,
           sleep: Callable[[float], None] = time.sleep, time_limit_ms: float = TIME_LIMIT_MS) -> ReplayResult:
    ids = [str(r["request_id"]) for r in requests]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate request_id in fixture")
    trigger_mode = any(r.get("steady") for r in requests)
    steady = {str(r["request_id"]) for r in requests if r.get("steady")}
    budgets = {str(r["request_id"]): int(r["output_tokens"]) for r in requests}

    pending: list[tuple[float, int, dict]] = []  # (scheduled ms, fixture index, request)
    held: list[tuple[int, dict]] = []
    for i, r in enumerate(requests):
        if trigger_mode and not r.get("steady"):
            held.append((i, r))
        else:
            pending.append((float(r["arrival_ms"]), i, r))

    tokens: dict[str, list[int]] = {rid: [] for rid in ids}
    commits: dict[str, list[float]] = {rid: [] for rid in ids}
    scheduled: dict[str, float] = {}
    delivered: list[str] = []
    delivered_set: set[str] = set()
    per_step: Counter[str] = Counter()
    result = ReplayResult(tokens, scheduled, commits, delivered_order=delivered)

    t0 = clock()

    def now_ms() -> float:
        return (clock() - t0) * 1000.0

    def emit(rid: Any, token: Any) -> None:
        t = now_ms()
        if rid not in delivered_set:
            raise ContractViolation(f"emit for undelivered/unknown request {rid!r}")
        if type(token) is not int:
            raise ContractViolation(f"{rid}: token {token!r} is {type(token).__name__}, not int")
        per_step[rid] += 1
        if per_step[rid] > MAX_COMMITS_PER_STEP:
            raise ContractViolation(f"{rid}: more than {MAX_COMMITS_PER_STEP} commits in one step")
        if len(tokens[rid]) >= budgets[rid]:
            raise ContractViolation(f"{rid}: more than {budgets[rid]} tokens")
        tokens[rid].append(token)
        commits[rid].append(t)
        if (trigger_mode and result.trigger_ms is None and rid in steady
                and len(tokens[rid]) == TRIGGER_TOKEN):
            result.trigger_ms = t
            pending.extend((t + float(r["arrival_ms"]), i, r) for i, r in held)
            held.clear()

    while True:
        if len(delivered) == len(ids) and all(len(tokens[r]) == budgets[r] for r in ids):
            break
        now = now_ms()
        if now > time_limit_ms:
            raise ReplayTimeout(f"replay exceeded {time_limit_ms / 1000:.0f} s")
        pending.sort(key=lambda p: (p[0], p[1]))
        n_due = sum(1 for p in pending if p[0] <= now)
        due, pending[:] = pending[:n_due], pending[n_due:]
        outstanding = any(len(tokens[r]) < budgets[r] for r in delivered)
        if not due and not outstanding:
            if not pending:
                raise RuntimeError("no work left and nothing to release (trigger never fired?)")
            result.idle_waits += 1
            sleep(max(0.0, (pending[0][0] - now) / 1000.0))
            continue
        arrivals = []
        for sched, _, r in due:
            rid = str(r["request_id"])
            scheduled[rid] = sched
            delivered.append(rid)
            delivered_set.add(rid)
            arrivals.append(dict(request_id=rid, arrival_ms=sched, prompt_ids=list(r["prompt_ids"]),
                                 output_tokens=int(r["output_tokens"])))
        per_step.clear()
        engine.step(arrivals, emit)
        result.steps += 1

    result.wall_ms = now_ms()
    return result
