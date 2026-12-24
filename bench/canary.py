"""Official Qwen canary: public-oracle.json, four greedy tokens the organizers generated on a Colab T4.

Every token path we have must reproduce them: the oracle with logits for every chunk position and with
last-position logits only, the baseline, and the optimized and ablation engines, alone and with the canary
sharing passes with the public Burst requests.

T4 usage:
    python -m bench.canary                   # or: python -m bench.run_all --stages canary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

CANARY = Path("public-oracle.json")
TokenPath = Callable[[dict], list[int]]  # request -> its committed tokens


def load_canary(path: Path = CANARY) -> dict:
    """The canary document, checked against the target we serve and the request envelope."""
    from engine.oracle import TARGET, TARGET_REVISION, validate_request

    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if (doc.get("target"), doc.get("revision")) != (TARGET, TARGET_REVISION):
        raise ValueError(f"canary is for {doc.get('target')}@{doc.get('revision')}, we serve {TARGET}@{TARGET_REVISION}")
    request, expected = doc["request"], doc["expected_token_ids"]
    validate_request(request["prompt_ids"], request["output_tokens"])
    if len(expected) != request["output_tokens"] or not all(type(t) is int for t in expected):
        raise ValueError("expected_token_ids must hold output_tokens ints")
    return doc


def check_paths(request: dict, expected: list[int], paths: dict[str, TokenPath],
                log: Callable[[str], None] = print) -> bool:
    """Runs every path on the canary request; True when all of them give the expected tokens."""
    ok = True
    for label, run in paths.items():
        try:
            got = run(request)
        except Exception as exc:  # a crash is a failure of that path, not of the whole check
            log(f"   {label:<34} CRASHED {type(exc).__name__}: {exc}")
            ok = False
            continue
        match = got == expected
        ok &= match
        log(f"   {label:<34} {got}  {'exact' if match else f'DIFFERS (want {expected})'}")
    return ok


def engine_path(make_engine: Callable[[], Any], company: list[dict] = ()) -> TokenPath:
    """The canary through a fresh engine, released in the same step as `company` (untimed, contract checked)."""
    from engine.check import run_untimed

    def run(request: dict) -> list[int]:
        return run_untimed(make_engine(), [[*company, request]])[request["request_id"]]
    return run


def real_paths(ctx: Any, company: list[dict]) -> dict[str, TokenPath]:
    from engine.oracle import HFStepper, oracle_generate
    from engine.variants import engine_factory

    def oracle(full_logits: bool) -> TokenPath:
        stepper = HFStepper(ctx.target, ctx.device, full_logits=full_logits)
        return lambda r: oracle_generate(stepper, r["prompt_ids"], r["output_tokens"])

    paths = {"oracle, full logits": oracle(True), "oracle, last-position logits": oracle(False)}
    for variant in ("baseline", "optimized", "ablation"):
        paths[f"{variant}, alone"] = engine_path(engine_factory(ctx, variant))
    paths[f"optimized, with {len(company)} burst requests"] = engine_path(engine_factory(ctx, "optimized"), company)
    return paths


def run_canary(ctx: Any, inputs: dict, path: Path = CANARY, log: Callable[[str], None] = print) -> bool:
    import torch
    import transformers

    doc = load_canary(path)
    ours = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__}
    for key, value in ours.items():
        if doc.get(key) != value:
            log(f"   note: canary made with {key} {doc.get(key)!r}, running on {value!r}")
    company = [r for r in inputs.get("burst", []) if r["request_id"] != doc["request"]["request_id"]]
    return check_paths(doc["request"], doc["expected_token_ids"], real_paths(ctx, company), log)


def main() -> None:
    from engine.oracle import load_target
    from engine.variants import make_context

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--canary", type=Path, default=CANARY)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    args = parser.parse_args()
    ctx = make_context(load_target("cuda"), "cuda")
    ok = run_canary(ctx, json.loads(args.inputs.read_text(encoding="utf-8")), args.canary)
    print("CANARY OK" if ok else "CANARY FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
