"""Baseline engine checks with a fake model. Run with `python -m tests.test_baseline` (no torch needed)."""
from __future__ import annotations

import random

from engine.baseline import BaselineEngine
from engine.check import ContractError, run_untimed
from engine.oracle import oracle_generate

VOCAB = 50


class HashStepper:
    """Fake model whose logits depend on the whole sequence so far (so cache mix-ups change
    tokens). Values are small integers, so argmax ties are frequent. Logs every forward."""

    def __init__(self, log: list | None = None, name: str = ""):
        self.log = log
        self.name = name
        self.seq: list[int] = []

    def reset(self) -> None:
        self.seq = []

    def forward(self, token_ids):
        if self.log is not None:
            self.log.append((self.name, len(token_ids)))
        self.seq.extend(token_ids)
        key = hash(tuple(self.seq))
        return [(key // (i + 1) + i * i) % 7 for i in range(VOCAB)]


def make_request(rid, prompt_len, budget, seed):
    rng = random.Random(seed)
    return dict(request_id=rid, arrival_ms=0.0, prompt_ids=[rng.randrange(VOCAB) for _ in range(prompt_len)],
                output_tokens=budget)


def test_matches_oracle_with_queueing():
    rng = random.Random(7)
    lens = [1, 2, 127, 128, 129, 255, 256, 300, 511, 512, 700, 768]
    requests = [make_request(f"r{i}", rng.choice(lens), rng.randint(1, 64), i) for i in range(20)]
    expected = {r["request_id"]: oracle_generate(HashStepper(), r["prompt_ids"], r["output_tokens"])
                for r in requests}
    # all at once (12 wait in the queue), one per step, and irregular bursts with empty steps between
    patterns = [[requests], [[r] for r in requests],
                [requests[:3], [], [], requests[3:11], [], requests[11:], []]]
    for releases in patterns:
        engine = BaselineEngine(HashStepper, max_active=8)
        assert run_untimed(engine, releases) == expected
        assert not engine.has_work
        assert len(engine.active) == 0 and len(engine.waiting) == 0


def test_schedule_order():
    log: list = []
    names = iter(["A", "B", "C"])  # steppers are created at admission, in FIFO order
    engine = BaselineEngine(lambda: HashStepper(log, name=next(names)), max_active=2)
    reqs = [make_request("A", 200, 2, 1), make_request("B", 50, 3, 2), make_request("C", 10, 1, 3)]
    steps = []
    emits = []
    pending = [reqs]
    while True:
        log.clear()
        engine.step(pending.pop() if pending else [], lambda rid, tok: emits.append(rid))
        steps.append(list(log))
        if not engine.has_work:
            break
    assert steps == [
        [("A", 128)],             # nothing decoding yet; A prefill chunk 1
        [("A", 72)],              # A final chunk -> A's first token
        [("A", 1), ("B", 50)],    # decode A (done); then B prefill -> B's first token
        [("B", 1), ("C", 10)],    # C admitted into A's slot; decode B; C prefill -> C done (1 token)
        [("B", 1)],               # decode B -> done
    ], steps
    assert emits == ["A", "A", "B", "B", "C", "B"]
    assert engine.stats["decode_forwards"] == 3 and engine.stats["prefill_forwards"] == 4


def test_contract_checker_catches_violations():
    class Cheater:
        has_work = False

        def __init__(self, mode):
            self.mode = mode

        def step(self, arrivals, emit):
            for a in arrivals:
                if self.mode == "float":
                    emit(a["request_id"], 3.0)
                elif self.mode == "too_many":
                    for _ in range(9):
                        emit(a["request_id"], 1)
                elif self.mode == "unknown":
                    emit("nope", 1)

    req = make_request("x", 4, 20, 0)
    for mode in ("float", "too_many", "unknown"):
        try:
            run_untimed(Cheater(mode), [[req]], max_steps=5)
        except ContractError:
            continue
        raise AssertionError(f"checker missed {mode}")


def test_rejects_duplicate_ids():
    engine = BaselineEngine(HashStepper)
    req = make_request("dup", 5, 2, 0)
    engine.step([req], lambda *_: None)
    try:
        engine.step([req], lambda *_: None)
    except ValueError:
        return
    raise AssertionError("duplicate request id accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
