"""Optimized engine: one lockstep pass per step, with exact prefix reuse.

Each step:
  1. admit waiting requests in arrival order, up to `max_active`;
  2. build one pass: one token for EVERY decoding request, then 128-token prefill chunks while the pass
     stays within `pass_budget` (a decode costs 1 unit, a full chunk 2). At least one chunk always runs, so
     new requests progress; the budget bounds how long a pass can stall the running streams;
  3. run the pass (engine/lockstep.py) and emit its tokens immediately.

Prefix reuse: a chunk boundary is described by every token before it, and the oracle's chunking is fixed, so
two prompts that agree up to a boundary have identical KV there. Finished chunks are kept for the replay and
later requests start from the longest match. Nothing is recomputed differently, so it cannot change tokens.

Ablation (`lockstep=False`): the same schedule and prefix reuse, but every item gets its own forward and its
token is emitted right after it. The only difference is sharing the pass.
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Any, Callable

from engine.oracle import CHUNK, validate_request

Emit = Callable[[str, int], None]
PASS_BUDGET = 8  # chosen by simulation with measured T4 costs; 12+ lengthened Pressure gaps
DECODE_COST, CHUNK_COST = 1, 2


class _Request:
    __slots__ = ("rid", "prompt", "budget", "state", "done", "last", "emitted")

    def __init__(self, rid: str, prompt: list[int], budget: int):
        self.rid, self.prompt, self.budget = rid, prompt, budget
        self.state: Any = None
        self.done = 0                  # prompt tokens already in the cache
        self.last: int | None = None   # last committed token; None while in prefill
        self.emitted = 0


class OptimizedEngine:
    def __init__(self, runner: Any, max_active: int = 8, lockstep: bool = True, prefix_reuse: bool = True,
                 pass_budget: int = PASS_BUDGET, chunk: int = CHUNK):
        self.runner, self.max_active, self.chunk = runner, max_active, chunk
        self.lockstep, self.prefix_reuse, self.pass_budget = lockstep, prefix_reuse, pass_budget
        self.waiting: deque[_Request] = deque()
        self.active: list[_Request] = []
        self.seen: set[str] = set()
        self.prefixes: dict[tuple[int, ...], tuple[Any, int | None]] = {}  # prefix -> (state, first token)
        self.stats: Counter[str] = Counter()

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
            self.waiting.append(_Request(rid, list(a["prompt_ids"]), int(a["output_tokens"])))
        while self.waiting and len(self.active) < self.max_active:
            req = self.waiting.popleft()
            req.state = self.runner.new_state()
            self.active.append(req)
        if not self.active:
            return
        self.stats["steps"] += 1

        decoding = [r for r in self.active if r.last is not None]
        work = [(r, [r.last], True) for r in decoding]
        cost = DECODE_COST * len(work)
        chunks = 0
        for r in self.active:
            if r.last is not None:
                continue
            self._reuse_prefix(r, emit)
            if r.last is not None or (chunks and cost + CHUNK_COST > self.pass_budget):
                continue
            piece = r.prompt[r.done:r.done + self.chunk]
            work.append((r, piece, r.done + len(piece) == len(r.prompt)))
            cost += CHUNK_COST
            chunks += 1
        if work:
            self.stats[f"decode_batch_{len(decoding)}"] += 1
            for group in ([work] if self.lockstep else [[w] for w in work]):
                tokens = self.runner.run([(r.state, ids, want) for r, ids, want in group])
                self.stats["forwards"] += 1
                for (r, ids, want), token in zip(group, tokens):
                    self._advance(r, ids, token, emit)
        self.active = [r for r in self.active if r.emitted < r.budget]

    def _advance(self, r: _Request, ids: list[int], token: int | None, emit: Emit) -> None:
        if r.last is None:
            r.done += len(ids)
            self.stats["prefill_tokens"] += len(ids)
            if self.prefix_reuse:
                self.prefixes[tuple(r.prompt[:r.done])] = (r.state.fork(), token)
        else:
            self.stats["decode_tokens"] += 1
        if token is not None:
            self._commit(r, token, emit)

    def _commit(self, r: _Request, token: int, emit: Emit) -> None:
        r.last = int(token)
        r.emitted += 1
        emit(r.rid, r.last)
        if r.emitted >= r.budget:
            r.state = None

    def _reuse_prefix(self, r: _Request, emit: Emit) -> None:
        """Jump to the longest finished chunk boundary of an identical prefix, if it is further along."""
        if not self.prefix_reuse:
            return
        size = len(r.prompt)
        for end in [size, *range((size - 1) // self.chunk * self.chunk, r.done, -self.chunk)]:
            state, token = self.prefixes.get(tuple(r.prompt[:end]), (None, None))
            if state is None or (end == size and token is None):
                continue               # a longer prompt's boundary has no first token: run the last chunk
            self.stats["reused_tokens"] += end - r.done
            r.state, r.done = state.fork(), end
            if end == size:
                self._commit(r, token, emit)
            return
