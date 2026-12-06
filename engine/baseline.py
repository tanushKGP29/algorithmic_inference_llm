"""Reference (baseline) engine, implemented exactly as the problem statement describes.

* FIFO admission: arrivals queue in delivery order; up to `max_active` (8) are admitted.
* Each step, in this order:
    1. decode one token for every request that was already decoding when the step began,
       in admission order, one request per forward;
    2. run one prefill chunk (<= 128 tokens) for the oldest admitted request still in prefill,
       one request per forward. When that chunk completes the prompt, its last-position logits
       give the request's first token, which is committed immediately.
* Each committed token is emitted as soon as it is host-ready and fed to the next decode forward.
* EOS is an ordinary token; every request commits exactly `output_tokens` tokens.
* Admission happens at the start of a step; slots freed during a step are refilled next step.

The engine is model-agnostic: it drives one `Stepper` (engine/oracle.py) per request, each with its
own KV cache, so its numerics are those of the oracle (single request per forward, same chunks).
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Callable, Sequence

from engine.oracle import CHUNK, Stepper, greedy_token, validate_request

Emit = Callable[[str, int], None]


class _Request:
    __slots__ = ("rid", "prompt", "budget", "stepper", "prefilled", "out")

    def __init__(self, rid: str, prompt: Sequence[int], budget: int):
        self.rid = rid
        self.prompt = list(prompt)
        self.budget = budget
        self.stepper: Stepper | None = None
        self.prefilled = 0
        self.out: list[int] = []

    @property
    def in_prefill(self) -> bool:
        return self.prefilled < len(self.prompt)

    @property
    def done(self) -> bool:
        return len(self.out) >= self.budget


class BaselineEngine:
    def __init__(self, stepper_factory: Callable[[], Stepper], max_active: int = 8, chunk: int = CHUNK):
        self.stepper_factory = stepper_factory
        self.max_active = max_active
        self.chunk = chunk
        self.waiting: deque[_Request] = deque()
        self.active: list[_Request] = []  # admission order
        self.seen: set[str] = set()
        self.stats: Counter[str] = Counter()  # steps, decode_forwards, prefill_forwards, prefill_tokens, commits

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.active)

    def step(self, arrivals: list[dict], emit: Emit) -> None:
        for a in arrivals:
            rid = str(a["request_id"])
            if rid in self.seen:
                raise ValueError(f"duplicate request_id {rid!r}")
            validate_request(a["prompt_ids"], a["output_tokens"])
            self.seen.add(rid)
            self.waiting.append(_Request(rid, a["prompt_ids"], int(a["output_tokens"])))
        while self.waiting and len(self.active) < self.max_active:
            req = self.waiting.popleft()
            req.stepper = self.stepper_factory()
            self.active.append(req)
        if not self.active:
            return
        self.stats["steps"] += 1

        # 1. decode: requests already decoding at step start, admission order
        for req in [r for r in self.active if r.out and not r.done]:
            logits = req.stepper.forward([req.out[-1]])
            self.stats["decode_forwards"] += 1
            self._commit(req, greedy_token(logits), emit)

        # 2. one prefill chunk for the oldest request still in prefill
        for req in self.active:
            if req.in_prefill:
                piece = req.prompt[req.prefilled:req.prefilled + self.chunk]
                logits = req.stepper.forward(piece)
                req.prefilled += len(piece)
                self.stats["prefill_forwards"] += 1
                self.stats["prefill_tokens"] += len(piece)
                if not req.in_prefill:
                    self._commit(req, greedy_token(logits), emit)
                break

        self.active = [r for r in self.active if not r.done]

    def _commit(self, req: _Request, token: int, emit: Emit) -> None:
        req.out.append(token)
        self.stats["commits"] += 1
        emit(req.rid, int(token))
        if req.done:
            req.stepper = None  # release this request's KV cache
