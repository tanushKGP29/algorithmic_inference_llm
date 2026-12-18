"""Measure the candidate mechanisms before building on them: are they faster, and still exact?

    python -m bench.run_all --stages probe      # on the T4; writes results/probe.json

Timing: one forward at decode batch 1-8 and at several prefill chunk sizes. `launch` is the time until
the Python call returns, `total` the time until the GPU has finished, `gpu_busy` the summed kernel time.
launch close to total means the CPU, not the GPU, is the bottleneck.

Exactness: the reference is the oracle path (one request, 128-token chunks, full logits). Each candidate
is teacher-forced with the reference tokens, so every position is tested independently:
  flips       positions where the candidate picks another token (each one would break a request)
  max_shift   largest change of the reference's top-1 minus top-2 logit gap (the rounding noise)
  risky       reference positions whose gap is no larger than that noise
Prompts: the 24 public requests plus 24 harder synthetic ones.
"""
from __future__ import annotations

import random
import time
from pathlib import Path
from statistics import median
from typing import Any, Callable

from engine.batching import greedy_tokens, stack_caches
from engine.oracle import CHUNK, HFStepper, write_json

MIXED_LENGTHS = [768, 128, 512, 256, 640, 384, 100, 300]
CONFIGS = [(8, 128), (4, 128), (2, 128), (8, 256), (8, 768)]  # (decode batch, prefill chunk)


def stress_requests(public: dict, n: int = 24, budget: int = 32, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    text = [r["prompt_ids"] for r in public["pressure"] if len(r["prompt_ids"]) == 768]
    lengths = [1, 5, 33, 127, 129, 200, 255, 257, 300, 400, 511, 513, 600, 650, 700, 767, 768]
    out = []
    for i in range(n):
        length, source = rng.choice(lengths), rng.choice(text)
        if i % 3 == 0:      # random token IDs: flat distributions, many near-ties
            prompt = [rng.randrange(151643) for _ in range(length)]
        elif i % 3 == 1:    # real text with its sentences out of order
            pieces = [source[j:j + 16] for j in range(0, 768, 16)]
            rng.shuffle(pieces)
            prompt = sum(pieces, [])[:length]
        else:               # shared prefix, then a different ending
            prompt = (text[0][:length // 2] + [rng.randrange(151643) for _ in range(length)])[:length]
        out.append(dict(request_id=f"x{i}", arrival_ms=0.0, prompt_ids=prompt, output_tokens=budget))
    return out


def prefill(model: Any, device: str, prompt: list[int], chunk: int, full_logits: bool = False):
    stepper = HFStepper(model, device, full_logits=full_logits)
    logits = None
    for start in range(0, len(prompt), chunk):
        logits = stepper.forward(prompt[start:start + chunk])
    return stepper, logits


def reference_run(model: Any, device: str, req: dict) -> dict:
    """Oracle tokens plus, per position, the runner-up token and the top-1/top-2 gap."""
    stepper, row = prefill(model, device, req["prompt_ids"], CHUNK, full_logits=True)
    tokens, runner_up, gaps = [], [], []
    while True:
        token = greedy_tokens(row.unsqueeze(0))[0]
        values, ids = (t.tolist() for t in row.float().topk(2))
        other = ids[1] if ids[0] == token else ids[0]
        tokens.append(token)
        runner_up.append(other)
        gaps.append(values[0] - values[1])
        if len(tokens) == req["output_tokens"]:
            return dict(tokens=tokens, runner_up=runner_up, gaps=gaps)
        row = stepper.forward([token])


def exactness(model: Any, device: str, groups: list[list[dict]], refs: dict, batch: int, chunk: int) -> dict:
    flips, shifts, seen_gaps = [], [], []

    def compare(rows: Any, rids: list[str], pos: int) -> None:
        import torch

        picked = greedy_tokens(rows)
        a = torch.tensor([[refs[r]["tokens"][pos], refs[r]["runner_up"][pos]] for r in rids], device=rows.device)
        top = rows.float().gather(1, a).tolist()
        for rid, got, (first, second) in zip(rids, picked, top):
            gap = refs[rid]["gaps"][pos]
            shifts.append(abs((first - second) - gap))
            seen_gaps.append(gap)
            if got != refs[rid]["tokens"][pos]:
                flips.append(dict(request=rid, position=pos, got=got, want=refs[rid]["tokens"][pos], gap=gap))

    for family in groups:
        for start in range(0, len(family), batch):
            group = family[start:start + batch]
            rids = [r["request_id"] for r in group]
            steppers = []
            for r in group:
                stepper, row = prefill(model, device, r["prompt_ids"], chunk)
                compare(row.unsqueeze(0), [r["request_id"]], 0)
                steppers.append(stepper)
            state = stack_caches([s.cache for s in steppers])
            for pos in range(1, min(r["output_tokens"] for r in group)):
                compare(state.decode(model, [refs[r]["tokens"][pos - 1] for r in rids]), rids, pos)
    noise = max(shifts)
    return dict(batch=batch, chunk=chunk, positions=len(shifts), flips=flips,
                inexact_requests=sorted({f["request"] for f in flips}),
                max_shift=noise, median_shift=median(shifts), risky=sum(g <= noise for g in seen_gaps))


def timings(model: Any, device: str, text: list[int], log: Callable[[str], None], repeats: int = 10) -> list[dict]:
    import torch

    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    rows = []

    def measure(name: str, fn: Callable[[], Any], setup: Callable[[], Any] = lambda: None) -> None:
        launch, total = [], []
        for i in range(repeats + 2):
            setup()
            sync()
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            sync()
            t2 = time.perf_counter()
            if i >= 2:
                launch.append((t1 - t0) * 1000)
                total.append((t2 - t0) * 1000)
        busy = None
        if cuda:
            try:
                from torch.profiler import ProfilerActivity, profile
                setup()
                sync()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    fn()
                    sync()
                busy = sum(e.self_device_time_total for e in prof.key_averages()) / 1000
            except Exception as exc:  # the profiler is a bonus; never lose the run over it
                log(f"(profiler unavailable: {type(exc).__name__}: {exc})")
        rows.append(dict(name=name, launch_ms=median(launch), total_ms=median(total), max_ms=max(total),
                         gpu_busy_ms=busy))
        log(f"{name:<28} launch {median(launch):7.1f}  total {median(total):7.1f}  max {max(total):7.1f}  "
            f"gpu_busy {'-' if busy is None else format(busy, '.1f')} ms")

    for length in (128, 768):
        stepper, _ = prefill(model, device, text[:length], CHUNK)
        measure(f"decode single, kv {length}", lambda: stepper.forward([17]))
    caches = [prefill(model, device, text[:n], CHUNK)[0].cache for n in MIXED_LENGTHS]
    for b in range(1, 9):
        state = stack_caches(caches[:b])
        measure(f"decode batch {b}, mixed kv", lambda: state.decode(model, [17] * b))
    measure("stack 8 caches", lambda: stack_caches(caches))
    for chunk in (32, 64, 128, 256, 512, 768):
        fresh = HFStepper(model, device, full_logits=False)
        measure(f"prefill {chunk}", lambda: fresh.forward(text[:chunk]), setup=fresh.reset)
    fresh = HFStepper(model, device, full_logits=True)
    measure("prefill 128, full logits", lambda: fresh.forward(text[:128]), setup=fresh.reset)
    return rows


def run_probe(model: Any, inputs: dict, committed: dict, out: Path, device: str = "cuda",
              log: Callable[[str], None] = print, configs=CONFIGS, repeats: int = 10,
              stress: list[dict] | None = None) -> bool:
    """Returns True when the reference run reproduces the committed oracle tokens."""
    stress = stress_requests(inputs) if stress is None else stress
    result: dict = {"mixed_lengths": MIXED_LENGTHS}
    text = next(r["prompt_ids"] for r in inputs["pressure"] if len(r["prompt_ids"]) == 768)
    result["timings"] = timings(model, device, text, log, repeats)
    write_json(out, result)

    steady = [r for r in inputs["pressure"] if r.get("steady")]
    late = [r for r in inputs["pressure"] if not r.get("steady")]
    groups = [g for g in (inputs["burst"], steady, late, stress) if g]
    refs = {r["request_id"]: reference_run(model, device, r) for g in groups for r in g}
    expected = {**committed["burst"], **committed["pressure"]}
    differs = [rid for rid, toks in expected.items() if rid in refs and refs[rid]["tokens"] != toks]
    gaps = [g for ref in refs.values() for g in ref["gaps"]]
    result["reference"] = dict(differs_from_committed=differs, positions=len(gaps),
                               exact_ties=sum(g == 0 for g in gaps), gap_under_0_1=sum(g < 0.1 for g in gaps))
    log(f"reference: {len(refs)} requests, differs from committed oracle: {differs or 'none'}; "
        f"{result['reference']}")
    result["exactness"] = []
    for batch, chunk in configs:
        row = exactness(model, device, groups, refs, batch, chunk)
        result["exactness"].append(row)
        write_json(out, result)
        log(f"batch {batch} chunk {chunk}: {len(row['flips'])} flips / {row['positions']} positions, "
            f"inexact requests {row['inexact_requests'] or 'none'}, max_shift {row['max_shift']:.4f}, "
            f"median_shift {row['median_shift']:.4f}, risky {row['risky']}")
        for f in row["flips"][:10]:
            log(f"    {f}")
    return not differs
