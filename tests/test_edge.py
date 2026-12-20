"""The edge suite itself, with a fake model: full-size traces pass, and broken engines are caught.
Run with `python -m tests.test_edge` (no torch needed)."""
from __future__ import annotations

import json
from pathlib import Path

from bench.edge import build_traces, run_edge
from engine.optimized import OptimizedEngine
from engine.oracle import oracle_generate
from tests.test_baseline import HashStepper
from tests.test_optimized import FakeRunner

PUBLIC = json.loads((Path(__file__).resolve().parents[1] / "public-inputs.json").read_text(encoding="utf-8"))


def oracle(prompt, n):
    return oracle_generate(HashStepper(), prompt, n), None


def run(make_engine, traces):
    return run_edge(make_engine, oracle, traces, timed=False, log=lambda m: None)


def test_traces_are_repeatable_and_cover_the_cases():
    traces = build_traces(PUBLIC)                      # also asserts the hidden-trace envelope
    assert traces == build_traces(PUBLIC)
    requests = [r for t in traces.values() for r in t]
    lengths = {len(r["prompt_ids"]) for r in requests}
    assert {1, 2, 127, 128, 129, 255, 256, 257, 767, 768} <= lengths
    assert {1, 64} <= {r["output_tokens"] for r in requests}
    assert sum(len(t) > 8 for t in traces.values()) >= 8
    assert any(t != sorted(t, key=lambda r: r["arrival_ms"]) for t in traces.values())


def test_engine_is_exact_on_every_trace():
    traces = build_traces(PUBLIC)
    for lockstep in (True, False):
        result = run(lambda: OptimizedEngine(FakeRunner(), lockstep=lockstep), traces)
        assert result["exact"], {n: r["problems"][:2] for n, r in result["traces"].items() if r["problems"]}
        assert sum(r["idle_waits"] for r in result["traces"].values()) > 0
        assert result["traces"]["shared and near-matching prefixes"]["stats"]["reused_tokens"] > 1000


def test_broken_engines_are_caught():
    class SloppyPrefix(OptimizedEngine):
        """Ignores the last token of a prefix when looking it up."""
        def _reuse_prefix(self, r, emit):
            self.prefixes.update({(*p[:-1], r.prompt[len(p) - 1]): v for p, v in list(self.prefixes.items())
                                  if len(p) <= len(r.prompt)})
            super()._reuse_prefix(r, emit)

    class StopsAtRepeat(OptimizedEngine):
        """Ends a request early, like an engine that treats some token as EOS."""
        def _commit(self, r, token, emit):
            super()._commit(r, token, emit)
            if token % 7 == 0:
                r.emitted = r.budget

    class LosesLateArrivals(OptimizedEngine):
        """Forgets the queue beyond the eight active requests."""
        def step(self, arrivals, emit):
            super().step(arrivals, emit)
            self.waiting.clear()

    traces = build_traces(PUBLIC, fuzz=0)
    caught_by = {SloppyPrefix: "shared and near-matching prefixes", StopsAtRepeat: "irregular arrivals",
                 LosesLateArrivals: "one-token prompts"}
    for broken, name in caught_by.items():
        result = run(lambda: broken(FakeRunner()), {name: traces[name]})
        assert not result["exact"], broken.__name__


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
