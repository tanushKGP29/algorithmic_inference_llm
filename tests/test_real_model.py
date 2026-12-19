"""Real-model code-path checks on CPU (no GPU needed). Catches chunking / KV-cache / position bugs a
fake model cannot. Uses Qwen2.5-0.5B (same tokenizer and architecture family as the 1.5B target) in
FP32 on CPU, so it checks logic, not T4 FP16 numerics.

    python -m tests.test_real_model                    # ~1 GB download on first run
    MODEL=Qwen/Qwen2.5-1.5B python -m tests.test_real_model

Checks:
  1. cache path vs. no cache: chunked + KV-cached oracle tokens equal the argmax of ONE full forward
     over prompt + generated tokens (independent of HFStepper; the strongest check here);
  2. baseline engine (queueing > 8, two release patterns) == oracle, token for token;
  3. submission.make_engine("optimized"/"ablation") == oracle;
  4. logits_to_keep=1 == full logits;
  5. batched decode with left-padded mixed-length caches == oracle;
  6. lockstep passes (engine/lockstep.py) == separate forwards.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
_STATE: dict = {}


def _setup():
    if _STATE:
        return _STATE
    import torch

    from engine.oracle import DRAFT, DRAFT_REVISION, TARGET, TARGET_REVISION, load_model

    name = os.environ.get("MODEL", DRAFT)
    revision = {DRAFT: DRAFT_REVISION, TARGET: TARGET_REVISION}.get(name)
    torch.manual_seed(0)
    t0 = time.time()
    model = load_model(name, revision, "cpu", torch.float32)
    print(f"  loaded {name} on CPU in {time.time() - t0:.0f} s")

    public = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    text_ids = public["burst"][1]["prompt_ids"]  # real tokenized text, 512 ids
    rng = random.Random(0)
    vocab = model.config.vocab_size
    shared = text_ids[:200]
    specs = [  # (prompt, output_tokens): short, non-aligned, chunk edges, shared prefixes, random ids
        (text_ids[:1], 4), (text_ids[:7], 9), (text_ids[:127], 3), (text_ids[:128], 5), (text_ids[:129], 2),
        (shared + [rng.randrange(vocab) for _ in range(60)], 6), (shared + text_ids[300:360], 4),
        ([rng.randrange(150000) for _ in range(300)], 5), ((text_ids * 2)[:768], 3), (text_ids[:40], 1),
    ]
    requests = [dict(request_id=f"r{i}", arrival_ms=0.0, prompt_ids=p, output_tokens=n)
                for i, (p, n) in enumerate(specs)]
    _STATE.update(torch=torch, model=model, requests=requests,
                  ctx=SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8))
    return _STATE


def _oracle_tokens():
    s = _setup()
    if "oracle" not in s:
        from engine.oracle import HFStepper, oracle_generate

        stepper = HFStepper(s["model"], "cpu", full_logits=True)
        s["oracle"] = {r["request_id"]: oracle_generate(stepper, r["prompt_ids"], r["output_tokens"])
                       for r in s["requests"]}
    return s["oracle"]


def test_cache_path_matches_full_forward():
    s = _setup()
    torch, model = s["torch"], s["model"]
    oracle = _oracle_tokens()
    for r in s["requests"]:
        prompt, out = r["prompt_ids"], oracle[r["request_id"]]
        seq = torch.tensor([prompt + out[:-1]])
        with torch.inference_mode():
            logits = model(input_ids=seq, use_cache=False).logits[0]
        rows = logits[len(prompt) - 1:]
        for k, (row, tok) in enumerate(zip(rows, out)):
            full_tok = int(torch.argmax(row))
            if full_tok != tok:
                top = torch.topk(row, 2).values
                raise AssertionError(f"{r['request_id']} position {k}: cached path {tok}, full forward {full_tok} "
                                     f"(top-2 margin {float(top[0] - top[1]):.2e})")


def test_baseline_matches_oracle():
    from engine.check import compare, run_untimed
    from engine.variants import build_engine

    s = _setup()
    oracle = _oracle_tokens()
    reqs = s["requests"]
    for releases in ([reqs], [[r] for r in reqs]):
        engine = build_engine(s["ctx"], "baseline")
        got = run_untimed(engine, releases)
        assert not compare(got, oracle), compare(got, oracle)


def test_submission_matches_oracle():
    import submission
    from engine.check import compare, run_untimed

    s = _setup()
    oracle = _oracle_tokens()
    for variant in ("optimized", "ablation"):
        got = run_untimed(submission.make_engine(s["ctx"], variant), [s["requests"]])
        assert not compare(got, oracle), (variant, compare(got, oracle))


def test_lockstep_logits_match_single_forwards():
    """Prefill chunks and decodes mixed in one pass give the logits of separate Transformers forwards.
    On CPU only near equality is expected (vector code depends on array position); the T4 probe checks bits."""
    from bench.probe import lockstep_exactness, reference_run

    s = _setup()
    refs = {r["request_id"]: reference_run(s["model"], "cpu", r, keep_logits=True) for r in s["requests"]}
    row = lockstep_exactness(s["model"], "cpu", [s["requests"]], refs)
    assert not row["flips"] and row["max_logit_diff"] < 1e-3, row


def test_last_logits_only_matches():
    from engine.oracle import HFStepper, oracle_generate

    s = _setup()
    oracle = _oracle_tokens()
    stepper = HFStepper(s["model"], "cpu", full_logits=False)
    for r in s["requests"]:
        assert oracle_generate(stepper, r["prompt_ids"], r["output_tokens"]) == oracle[r["request_id"]], r["request_id"]


def test_batched_decode_matches_oracle():
    """Left-padded batches of mixed KV lengths, through the same code the T4 probe uses."""
    import tempfile

    from bench.probe import run_probe, stress_requests

    s = _setup()
    public = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    small = {"burst": s["requests"], "pressure": [dict(r, output_tokens=4) for r in public["pressure"][3:6]]}
    stress = stress_requests(public, n=6, budget=6)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "probe.json"
        assert run_probe(s["model"], small, {"burst": _oracle_tokens(), "pressure": {}}, out, device="cpu",
                         configs=[(8, 128), (3, 256)], repeats=1, stress=stress,
                         log=lambda m: print(f"  {m}"))["ok"]
        result = json.loads(out.read_text(encoding="utf-8"))
    for row in result["exactness"]:
        assert not row["flips"] and row["max_shift"] < 0.01, row


if __name__ == "__main__":
    try:
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit("torch not installed: pip install torch --index-url https://download.pytorch.org/whl/cpu")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS {name} ({time.time() - t0:.0f} s)")
