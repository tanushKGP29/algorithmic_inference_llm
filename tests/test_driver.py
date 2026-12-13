"""Practice-driver and metrics checks on a simulated clock. Run with `python -m tests.test_driver`."""
from __future__ import annotations

from bench.driver import ContractViolation, ReplayTimeout, replay
from bench.metrics import nearest_rank_p95, summarize, trial_metrics
from engine.baseline import BaselineEngine
from engine.oracle import oracle_generate
from tests.test_baseline import HashStepper, make_request

FORWARD_S = 0.010        # simulated fixed cost per forward
PER_TOKEN_S = 0.0001     # plus a small per-token cost


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.t += seconds


class TimedStepper(HashStepper):
    def __init__(self, clock: FakeClock):
        super().__init__()
        self.clock = clock

    def forward(self, token_ids):
        self.clock.t += FORWARD_S + PER_TOKEN_S * len(token_ids)
        return super().forward(token_ids)


class LoggingEngine:
    """Wraps an engine and records (time_ms, arrivals) for every step."""

    def __init__(self, inner, clock):
        self.inner, self.clock, self.log = inner, clock, []

    def step(self, arrivals, emit):
        self.log.append((self.clock() * 1000.0, [dict(a) for a in arrivals]))
        self.inner.step(arrivals, emit)


def setup():
    clock = FakeClock()
    engine = LoggingEngine(BaselineEngine(lambda: TimedStepper(clock), max_active=8), clock)
    return clock, engine


def fixture(rid, prompt_len, budget, arrival_ms, seed, steady=None):
    r = make_request(rid, prompt_len, budget, seed)
    r["arrival_ms"] = arrival_ms
    if steady is not None:
        r["steady"] = steady
    return r


def expected_tokens(requests):
    return {r["request_id"]: oracle_generate(HashStepper(), r["prompt_ids"], r["output_tokens"]) for r in requests}


def test_burst_release_and_idle_wait():
    clock, engine = setup()
    reqs = [fixture("a", 300, 5, 0, 1), fixture("b", 40, 3, 0, 2), fixture("c", 10, 2, 50, 3),
            fixture("late", 130, 4, 5000, 4)]
    res = replay(engine, reqs, clock=clock, sleep=clock.sleep)
    assert res.token_ids == expected_tokens(reqs)
    assert res.scheduled_arrival_ms == {"a": 0.0, "b": 0.0, "c": 50.0, "late": 5000.0}
    for t, arrivals in engine.log:          # nothing is delivered before it is due
        for a in arrivals:
            assert a["arrival_ms"] <= t + 1e-9 and set(a) == {"request_id", "arrival_ms", "prompt_ids",
                                                              "output_tokens"}
    assert res.idle_waits == 1              # slept once, straight to t=5000
    late_delivery = next(t for t, arr in engine.log if any(a["request_id"] == "late" for a in arr))
    assert abs(late_delivery - 5000.0) < 1e-6
    # alone on the GPU: 2 prefill chunks (128 + 2 tokens) then its first token
    expected_first = 5000.0 + 1000 * (2 * FORWARD_S + 130 * PER_TOKEN_S)
    assert abs(res.commit_ms["late"][0] - expected_first) < 1e-6
    for c in res.commit_ms.values():
        assert c == sorted(c)
    # stopped right after the step that finished the last budget
    assert abs(res.wall_ms - res.commit_ms["late"][-1]) < 1e-6


def test_release_order_time_then_fixture():
    clock, engine = setup()
    reqs = [fixture("x", 5, 1, 20, 1), fixture("y", 5, 1, 0, 2), fixture("z", 5, 1, 20, 3), fixture("w", 5, 1, 0, 4)]
    clock.t = 0.0
    res = replay(engine, reqs, clock=clock, sleep=clock.sleep)
    assert res.delivered_order == ["y", "w", "x", "z"], res.delivered_order


def test_pressure_trigger():
    clock, engine = setup()
    steady = [fixture(f"s{i}", 20, 12, 0, i, steady=True) for i in range(4)]
    held = [fixture("p0", 200, 3, 0, 10, steady=False), fixture("p1", 200, 3, 0, 11, steady=False),
            fixture("p2", 50, 2, 40, 12, steady=False)]
    reqs = steady + held
    res = replay(engine, reqs, clock=clock, sleep=clock.sleep)
    assert res.token_ids == expected_tokens(reqs)
    trigger = min(res.commit_ms[s["request_id"]][3] for s in steady)
    assert res.trigger_ms == trigger
    assert res.scheduled_arrival_ms["p0"] == trigger and res.scheduled_arrival_ms["p1"] == trigger
    assert abs(res.scheduled_arrival_ms["p2"] - (trigger + 40)) < 1e-9
    for t, arrivals in engine.log:
        for a in arrivals:
            assert "steady" not in a
            if a["request_id"].startswith("p"):
                assert t >= trigger and a["arrival_ms"] == res.scheduled_arrival_ms[a["request_id"]]


def test_timeout_and_contract():
    clock = FakeClock()

    class Stuck:
        def step(self, arrivals, emit):
            clock.t += 1.0

    try:
        replay(Stuck(), [fixture("a", 5, 2, 0, 1)], clock=clock, sleep=clock.sleep)
        raise AssertionError("no timeout")
    except ReplayTimeout:
        pass

    class FloatEmitter:
        def step(self, arrivals, emit):
            for a in arrivals:
                emit(a["request_id"], 1.0)

    try:
        replay(FloatEmitter(), [fixture("a", 5, 2, 0, 1)], clock=FakeClock(), sleep=lambda s: None)
        raise AssertionError("float token accepted")
    except ContractViolation:
        pass


def test_metrics():
    assert nearest_rank_p95(list(range(1, 13))) == 12           # n=12 -> 12th value
    assert nearest_rank_p95([5, 1, 9, 3]) == 9                  # n=4  -> 4th value
    assert nearest_rank_p95(list(range(1, 21))) == 19           # n=20 -> 19th value
    trial = {"peak_allocated_mib": 100.0,
             "token_ids": {"s": [1, 2, 3], "q": [4]},
             "scheduled_arrival_ms": {"s": 0.0, "q": 30.0},
             "commit_ms": {"s": [10.0, 15.0, 45.0], "q": [50.0]}}
    m = trial_metrics(trial, {"s"}, reference={"s": [1, 2, 3], "q": [9]})
    assert m["p95_ttft_ms"] == 20.0 and m["makespan_ms"] == 50.0
    assert m["p95_worst_gap_ms"] == 30.0 and m["exact_fraction"] == 0.5
    practice = {"workloads": {"pressure": {"baseline": {"trials": [trial, trial, trial]}}}}
    inputs = {"pressure": [{"request_id": "s", "steady": True}, {"request_id": "q", "steady": False}]}
    row = summarize(practice, inputs)["pressure"]["baseline"]
    assert row["exact_fraction_min"] == 1.0 and row["p95_worst_gap_ms"] == 30.0 and row["trials"] == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
