"""Optimized engine checks with a fake model. Run with `python -m tests.test_optimized` (no torch needed)."""
from __future__ import annotations

import random

from engine.check import run_untimed
from engine.optimized import OptimizedEngine
from engine.oracle import greedy_token, oracle_generate
from tests.test_baseline import HashStepper, make_request


class FakeState:
    def __init__(self, seq=()):
        self.seq = tuple(seq)

    def fork(self):
        return FakeState(self.seq)


class FakeRunner:
    """Lockstep interface over HashStepper's logits; logs the item sizes of every pass."""

    def __init__(self):
        self.passes: list[list[int]] = []

    def new_state(self):
        return FakeState()

    def run(self, items):
        self.passes.append([len(ids) for _, ids, _ in items])
        assert len({id(state) for state, _, _ in items}) == len(items), "state used twice in one pass"
        out = []
        for state, ids, want in items:
            assert 1 <= len(ids) <= 128
            state.seq += tuple(ids)
            out.append(greedy_token(HashStepper().forward(state.seq)) if want else None)
        return out


def expected(requests):
    return {r["request_id"]: oracle_generate(HashStepper(), r["prompt_ids"], r["output_tokens"]) for r in requests}


def with_prompt(rid, prompt, budget):
    return dict(request_id=rid, arrival_ms=0.0, prompt_ids=list(prompt), output_tokens=budget)


def test_matches_oracle():
    rng = random.Random(3)
    base = make_request("base", 768, 1, 9)["prompt_ids"]
    requests = []
    for i in range(24):                            # half share prefixes of every kind, some are duplicates
        length = rng.choice([1, 2, 127, 128, 129, 255, 256, 257, 300, 512, 700, 768])
        prompt = base[:length] if i % 2 else make_request("x", length, 1, i)["prompt_ids"]
        if i % 6 == 1:
            prompt = prompt[:-1] + [(prompt[-1] + 1) % 50]  # near match: only the last token differs
        requests.append(with_prompt(f"r{i}", prompt, rng.randint(1, 64)))
    want = expected(requests)
    for releases in ([requests], [[r] for r in requests], [requests[:3], [], requests[3:11], [], requests[11:]]):
        for options in ({}, {"lockstep": False}, {"prefix_reuse": False}, {"pass_budget": 2}, {"pass_budget": 30}):
            engine = OptimizedEngine(FakeRunner(), **options)
            assert run_untimed(engine, releases) == want, options
            assert not engine.has_work


def test_every_stream_advances_each_step_and_passes_are_bounded():
    runner = FakeRunner()
    engine = OptimizedEngine(runner, pass_budget=8)
    steady = [make_request(f"s{i}", 100, 40, i) for i in range(4)]
    late = [make_request(f"p{i}", 768, 5, 50 + i) for i in range(6)]
    counts: list[dict] = []

    def step(arrivals):
        seen: dict = {}
        engine.step(arrivals, lambda rid, tok: seen.__setitem__(rid, seen.get(rid, 0) + 1))
        counts.append(seen)

    step(steady)
    while any(r.last is None for r in engine.active):
        step([])
    step(late)
    for _ in range(30):
        step([])
    streaming = [c for c in counts[-31:]]
    assert all(c.get(s["request_id"]) == 1 for c in streaming for s in steady)
    for sizes in runner.passes:
        decodes, chunks = sum(n == 1 for n in sizes), sum(n > 1 for n in sizes)
        assert decodes + 2 * chunks <= 8 or chunks == 1, sizes


def test_prefix_reuse_skips_finished_chunks():
    prompt = make_request("a", 300, 4, 1)["prompt_ids"]
    requests = [with_prompt("a", prompt, 4), with_prompt("same", prompt, 4),
                with_prompt("longer", prompt[:256] + [7] * 50, 4), with_prompt("shorter", prompt[:256], 4)]
    engine = OptimizedEngine(FakeRunner())
    assert run_untimed(engine, [requests[:1], [], [], [], requests[1:]]) == expected(requests)
    # same: all 300; longer: 256; shorter: 128 (its own last chunk must run to produce a first token)
    assert engine.stats["reused_tokens"] == 300 + 256 + 128, engine.stats
    assert engine.stats["prefill_tokens"] == 300 + 50 + 128


def test_ablation_changes_only_pass_sharing():
    requests = [make_request(f"r{i}", 200, 10, i) for i in range(6)]
    stats = {}
    for lockstep in (True, False):
        engine = OptimizedEngine(FakeRunner(), lockstep=lockstep)
        run_untimed(engine, [requests])
        stats[lockstep] = dict(engine.stats)
    shared, alone = stats[True].pop("forwards"), stats[False].pop("forwards")
    assert stats[True] == stats[False] and shared == stats[True]["steps"] and alone > 3 * shared


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
