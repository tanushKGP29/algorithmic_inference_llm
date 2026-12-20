"""Edge-case exactness: replay adversarial traces from the hidden-trace envelope and compare with the oracle.

    python -m bench.run_all --stages edge          # on the T4; writes results/edge.json
    python -m bench.edge --cpu                     # Qwen2.5-0.5B FP32 on CPU, short outputs: logic only

One wrong token zeroes a trace's latency score, so this covers what the public traces do not: 1-token prompts,
lengths around every 128-token boundary, 24 requests at once, near-matching prefixes, output budget 1,
irregular arrivals with ties and idle gaps, and random traces.

Every trace is replayed through bench/driver.py by the submitted adapter (`submission.make_engine`):
  * simulated clock: seeded step durations, so the arrival/step interleaving is irregular but repeatable. Each
    logits row the engine commits from is also compared bit for bit with the oracle's (as a 64-bit digest);
  * real clock (T4 only): as the judge does it, without instrumentation and with the 90 s limit.
The oracle runs every distinct prompt alone (engine/oracle.py's path), to its largest budget in the trace.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Callable

from bench.driver import TIME_LIMIT_MS, replay
from engine.check import compare
from engine.oracle import CHUNK, MAX_OUTPUT, MAX_PROMPT, validate_request, write_json

SIM_LIMIT_MS = 3_600_000.0   # simulated; only an engine that stopped making progress gets there
VOCAB = 151643              # ordinary token IDs; the special ones follow
SPECIAL = [151643, 151644, 151645]   # <|endoftext|> (EOS of the base model), <|im_start|>, <|im_end|>


# ---------------------------------------------------------------- traces

def build_traces(public: dict, seed: int = 0, fuzz: int = 3) -> dict[str, list[dict]]:
    """Trace name -> requests in the fixture format (`steady` marks Pressure traces)."""
    rng = random.Random(seed)
    texts = [r["prompt_ids"] for r in public["pressure"] if len(r["prompt_ids"]) == MAX_PROMPT]

    def text(length: int) -> list[int]:
        """Real text from a random starting point, so two calls practically never share a prefix."""
        source, at = rng.choice(texts), rng.randrange(MAX_PROMPT)
        return (source[at:] + source)[:length]

    def noise(length: int) -> list[int]:
        return [rng.randrange(VOCAB) for _ in range(length)]

    def prompt(length: int) -> list[int]:
        return noise(length) if rng.random() < 0.3 else text(length)

    def trace(rows: list[tuple], steady: int = 0) -> list[dict]:
        out = [dict(request_id=f"q{i}", arrival_ms=at, prompt_ids=list(p), output_tokens=n)
               for i, (at, p, n) in enumerate(rows)]
        for r in out[:steady]:
            r["steady"] = True
        return out

    def irregular(n: int) -> list[int]:
        """Offsets with ties, clusters a few ms apart and idle gaps, not sorted."""
        centres = [rng.randrange(0, 5001) for _ in range(max(1, n // 4))]
        return [min(5000, rng.choice(centres) + rng.choice([0, 0, 1, 7, 40, 150])) for _ in range(n)]

    traces: dict[str, list[dict]] = {}

    ones = [[t] for t in SPECIAL] + [noise(1) for _ in range(6)] + [text(1) for _ in range(5)]
    ones += [ones[0], ones[3], ones[3]]                        # identical 1-token prompts
    ones += [noise(2), text(2), text(3), [SPECIAL[0]] * 2, [SPECIAL[0]] * 5, text(4), noise(7)]
    traces["one-token prompts"] = trace([(0, p, rng.choice([1, 2, 9, 33, 64])) for p in ones])

    lengths = [126, 127, 128, 129, 130, 255, 256, 257, 383, 384, 385, 511, 512, 513, 639, 640, 641, 766, 767, 768]
    rng.shuffle(lengths)
    traces["chunk boundaries"] = trace([(at, prompt(n), rng.randint(4, 24))
                                        for at, n in zip(irregular(len(lengths)), lengths)])

    traces["24 at once, maximum load"] = trace([(0, prompt(MAX_PROMPT), MAX_OUTPUT) for _ in range(24)])

    a, b = text(MAX_PROMPT), text(MAX_PROMPT)

    def changed(at: int) -> list[int]:
        return [*a[:at], (a[at] + 1) % VOCAB, *a[at + 1:]]

    family = [a, a[:128], a[:129], a[:127], a[:256], a[:255], a[:640], a[:767], changed(767), changed(0),
              changed(127), changed(128), changed(640), a[:128] + b[:128], a[:300] + b[:200], a[:1]]
    rows = [(0, p, rng.randint(2, 12)) for p in family[:10]]   # computed while the prefixes are still in flight
    rows += [(2500, p, rng.randint(2, 12)) for p in family[10:]]
    rows += [(5000, p, rng.randint(8, 20)) for p in rng.sample(family, 8)]      # repeats, long since cached
    traces["shared and near-matching prefixes"] = trace(rows)

    traces["output budget 1"] = trace([(rng.choice([0, 0, 300, 301]), prompt(rng.choice([1, 5, 128, 129, 300, 768])), 1)
                                       for _ in range(24)])
    traces["irregular arrivals"] = trace([(at, prompt(rng.randint(1, MAX_PROMPT)), rng.randint(1, MAX_OUTPUT))
                                          for at in irregular(24)])

    steady = [(0, [p], n) for p, n in zip(noise(4), (12, 64, 12, 64))]
    late = [(at, prompt(rng.choice([1, 127, 129, 500, 768])), rng.randint(1, 40)) for at in irregular(20)]
    traces["pressure: 1-token steady, 20 late"] = trace(steady + late, steady=4)
    traces["pressure: smallest"] = trace([(0, prompt(n), 12) for n in (3, 128, 129, 768)] + [(0, prompt(768), 1)],
                                         steady=4)
    traces["live check: 4 short"] = trace([(20 * i, text(rng.randint(8, 60)), 16) for i in range(4)])
    traces["live check: 4 steady, 2 long"] = trace([(0, text(40 + i), 32) for i in range(4)]
                                                   + [(0, text(768), 8), (100, text(700), 8)], steady=4)

    for i in range(fuzz):
        def length() -> int:
            return rng.choice([rng.randint(1, 40), rng.randint(1, MAX_PROMPT), CHUNK * rng.randint(1, 6)])

        shared = text(MAX_PROMPT)

        def mixed() -> list[int]:
            n = length()
            keep = rng.randint(0, n) if rng.random() < 0.4 else 0
            return shared[:keep] + prompt(n - keep)

        n = rng.randint(1, 24)
        traces[f"random burst {i}"] = trace([(at, mixed(), rng.randint(1, MAX_OUTPUT)) for at in irregular(n)])
        n = rng.randint(1, 20)
        traces[f"random pressure {i}"] = trace(
            [(0, mixed(), rng.randint(12, MAX_OUTPUT)) for _ in range(4)]
            + [(at, mixed(), rng.randint(1, MAX_OUTPUT)) for at in irregular(n)], steady=4)

    for name, requests in traces.items():
        check_envelope(name, requests)
    return traces


def check_envelope(name: str, requests: list[dict]) -> None:
    """A trace the judge could not send would test nothing useful."""
    for r in requests:
        validate_request(r["prompt_ids"], r["output_tokens"])
        assert type(r["arrival_ms"]) is int and 0 <= r["arrival_ms"] <= 5000, (name, r["arrival_ms"])
    steady = [r for r in requests if r.get("steady")]
    assert len(requests) <= 24 and len(steady) in (0, 4), name
    if steady:
        assert len(requests) >= 5 and all(r["arrival_ms"] == 0 and r["output_tokens"] >= 12 for r in steady), name


# ---------------------------------------------------------------- replay

class SimClock:
    """Stands in for perf_counter/sleep; time passes only when a step ends or the driver sleeps."""

    def __init__(self, seed: int, low_ms: float = 5.0, high_ms: float = 400.0):
        self.now, self.rng, self.low, self.high = 0.0, random.Random(seed), low_ms / 1000, high_ms / 1000

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds + 1e-9    # never stop just short of a release because of rounding

    def wrap(self, engine: Any, on_emit: Callable[[str, int], None] | None = None) -> Any:
        clock = self

        class Stepped:
            def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
                def both(rid: str, token: int) -> None:
                    if on_emit:
                        on_emit(rid, token)
                    emit(rid, token)

                engine.step(arrivals, both)
                clock.now += clock.rng.uniform(clock.low, clock.high)

        return Stepped()


def digest(rows: Any) -> list[int]:
    """One 64-bit number per logits row; equal numbers mean equal bits (up to a 2^-60-ish collision chance)."""
    import torch

    bits = rows.contiguous().view({2: torch.int16, 4: torch.int32}[rows.element_size()]).long()
    generator = torch.Generator().manual_seed(1)
    weights = torch.randint(-2**62, 2**62, (rows.shape[-1],), generator=generator).to(rows.device) | 1
    return (bits * weights).sum(-1).tolist()


class RowRecorder:
    """Digests of the logits rows an engine commits from, per request and output position. Every wanted row of a
    pass is committed, in order, before the next pass; a commit with no row comes from prefix reuse."""

    def __init__(self, runner: Any):
        self.queue: list[int] = []
        self.seen: dict[str, int] = {}
        self.rows: dict[tuple[str, int], int] = {}
        inner = runner.forward

        def forward(items: Any) -> list[Any]:
            import torch

            assert not self.queue, "a computed token was not committed"
            out = inner(items)
            wanted = [row for row in out if row is not None]
            if wanted:
                self.queue = digest(torch.stack(wanted))
            return out

        runner.forward = forward       # instance attribute; LockstepRunner.run looks it up

    def on_emit(self, rid: str, token: int) -> None:
        pos = self.seen[rid] = self.seen.get(rid, -1) + 1
        if self.queue:
            self.rows[rid, pos] = self.queue.pop(0)


def model_oracle(model: Any, device: str) -> Callable[[list[int], int], tuple[list[int], list[int]]]:
    """(prompt, n) -> the oracle's tokens and a digest of the logits behind each of them."""
    from engine.oracle import HFStepper, oracle_generate

    def run(prompt: list[int], n: int) -> tuple[list[int], list[int]]:
        import torch

        stepper, rows = HFStepper(model, device, full_logits=True), []
        plain = stepper.forward

        def forward(ids: Any) -> Any:
            row = plain(ids)
            if stepper.length >= len(prompt):     # the last prefill chunk and every decode
                rows.append(row.clone())
            return row

        stepper.forward = forward
        tokens = oracle_generate(stepper, prompt, n)
        return tokens, digest(torch.stack(rows))

    return run


def run_edge(make_engine: Callable[[], Any], oracle: Callable[[list[int], int], tuple[list[int], list[int] | None]],
             traces: dict[str, list[dict]], timed: bool, log: Callable[[str], None] = print,
             save: Callable[[dict], None] = lambda result: None, eos: int = SPECIAL[0]) -> dict:
    """`exact`: every request of every replay equals the oracle and no replay broke the contract.
    `bitwise`: so does every logits row (only meaningful where the engine exposes `runner` and on the T4)."""
    result: dict = dict(exact=True, bitwise=True, traces={})
    for index, (name, requests) in enumerate(traces.items()):
        started = time.perf_counter()
        longest: dict[tuple[int, ...], int] = {}
        for r in requests:
            key = tuple(r["prompt_ids"])
            longest[key] = max(longest.get(key, 0), r["output_tokens"])
        refs = {p: oracle(list(p), n) for p, n in longest.items()}      # greedy: shorter budgets are prefixes
        want = {r["request_id"]: refs[tuple(r["prompt_ids"])][0][:r["output_tokens"]] for r in requests}
        row: dict = dict(requests=len(requests), tokens=sum(map(len, want.values())),
                         eos_tokens=sum(t.count(eos) for t in want.values()), problems=[])
        oracle_s = time.perf_counter() - started

        def attempt(label: str, engine: Any, **kwargs: Any) -> Any:
            try:
                got = replay(engine, requests, **kwargs)
            except Exception as exc:   # a crash, timeout or contract violation is a finding, keep going
                row["problems"].append(f"{label}: {type(exc).__name__}: {exc}")
                return None
            row["problems"] += [f"{label}: {p}" for p in compare(got.token_ids, want)]
            return got

        engine, clock = make_engine(), SimClock(seed=index)
        recorder = RowRecorder(engine.runner) if hasattr(getattr(engine, "runner", None), "forward") else None
        got = attempt("simulated", clock.wrap(engine, recorder and recorder.on_emit), clock=clock, sleep=clock.sleep,
                      time_limit_ms=SIM_LIMIT_MS)
        row["stats"] = dict(getattr(engine, "stats", {}) or {})
        row["idle_waits"] = got.idle_waits if got else None
        if recorder:
            by_id = {r["request_id"]: refs[tuple(r["prompt_ids"])][1] for r in requests}
            row["rows_compared"] = len(recorder.rows)
            row["rows_equal"] = sum(by_id[rid][pos] == d for (rid, pos), d in recorder.rows.items() if pos < len(by_id[rid]))
            result["bitwise"] &= row["rows_equal"] == row["rows_compared"]
        del engine
        if timed:
            got = attempt("timed", make_engine(), time_limit_ms=TIME_LIMIT_MS)
            row["timed_wall_ms"] = got.wall_ms if got else None

        result["exact"] &= not row["problems"]
        result["traces"][name] = row
        save(result)
        bits = f", logits {row['rows_equal']}/{row['rows_compared']} bitwise equal" if recorder else ""
        wall = f", timed replay {row['timed_wall_ms'] / 1000:.1f} s" if row.get("timed_wall_ms") else ""
        log(f"{'ok  ' if not row['problems'] else 'FAIL'} {name}: {row['requests']} requests, {row['tokens']} tokens "
            f"({row['eos_tokens']} EOS){bits}, {row['stats'].get('reused_tokens', 0)} prompt tokens reused{wall} "
            f"[oracle {oracle_s:.0f} s, total {time.perf_counter() - started:.0f} s]")
        for p in row["problems"][:8]:
            log(f"       {p}")
    return result


def shorten(traces: dict[str, list[dict]], budget: int, prompt_tokens: int) -> dict[str, list[dict]]:
    """Smaller traces for CPU runs: outputs capped (steady streams must still reach the 4th token that triggers
    the rest), and requests dropped once a trace holds `prompt_tokens`, which bounds the KV memory."""
    out = {}
    for name, rows in traces.items():
        total, kept = 0, []
        for r in rows:
            total += len(r["prompt_ids"])
            if total <= prompt_tokens:
                kept.append(dict(r, output_tokens=min(r["output_tokens"], budget)))
        out[name] = kept
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpu", action="store_true", required=True, help="the T4 run goes through bench.run_all")
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--variant", default="optimized", choices=("optimized", "ablation"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=int, default=9100, help="per trace")
    parser.add_argument("--fuzz", type=int, default=1)
    parser.add_argument("--out", type=Path, help="also write the result as JSON")
    args = parser.parse_args()

    import torch

    from engine.oracle import DRAFT, DRAFT_REVISION, load_model
    from engine.variants import engine_factory, make_context

    torch.set_num_threads(args.threads)
    model = load_model(DRAFT, DRAFT_REVISION, "cpu", torch.float32)
    traces = build_traces(json.loads(args.inputs.read_text(encoding="utf-8")), fuzz=args.fuzz)
    result = run_edge(engine_factory(make_context(model, "cpu"), args.variant), model_oracle(model, "cpu"),
                      shorten(traces, args.budget, args.prompt_tokens), timed=False,
                      log=lambda m: print(m, flush=True),
                      save=(lambda r: write_json(args.out, r)) if args.out else (lambda r: None))
    # On CPU, vector code depends on array position, so equal bits are not expected; equal tokens are.
    print("ALL EXACT" if result["exact"] else "INEXACT")
    raise SystemExit(0 if result["exact"] else 1)


if __name__ == "__main__":
    main()
