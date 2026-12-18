"""Ground-truth oracle: run each request alone, prefill in 128-token chunks, decode greedily.

This mirrors the judge's oracle (problem-statement.md, evaluation.md):
  * one request per forward, nothing batched;
  * the prompt is fed in consecutive chunks of at most CHUNK tokens;
  * the first output token comes from the last position of the final prefill chunk;
  * each committed token is fed back as a one-token decode forward;
  * greedy argmax with ties broken towards the LOWEST token ID;
  * EOS is an ordinary token: exactly `output_tokens` tokens are produced.

The generation loop (`oracle_generate`) is model-agnostic. It drives a `Stepper`, so the
same loop is checked against the synthetic adapter-canary.json logits (no torch needed) and
run against the real Qwen target on the T4 (`HFStepper`).

T4 usage (writes reference tokens for every public request):
    python -m engine.oracle --inputs public-inputs.json --out results/oracle-public.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

CHUNK = 128
MAX_PROMPT = 768
MAX_OUTPUT = 64
TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DRAFT = "Qwen/Qwen2.5-0.5B"  # same tokenizer; used for CPU tests of the real-model code path
DRAFT_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def greedy_token(logits: Any) -> int:
    """Index of the maximum logit, lowest index on ties. Accepts a torch tensor or a sequence."""
    if hasattr(logits, "dim"):  # torch.Tensor; compare in its own dtype (FP16 ties are real)
        import torch

        row = logits.reshape(-1)
        best = row.max()
        if torch.isnan(best):
            raise ValueError("NaN in logits")
        return int(torch.nonzero(row == best)[0].item())
    best = max(logits)
    if isinstance(best, float) and math.isnan(best):
        raise ValueError("NaN in logits")
    return next(i for i, v in enumerate(logits) if v == best)


class Stepper(Protocol):
    """One sequence's model state. `forward` appends tokens and returns last-position logits."""

    def reset(self) -> None: ...

    def forward(self, token_ids: Sequence[int]) -> Any: ...


def validate_request(prompt_ids: Sequence[int], output_tokens: int) -> None:
    if not 1 <= len(prompt_ids) <= MAX_PROMPT:
        raise ValueError(f"prompt length {len(prompt_ids)} outside 1..{MAX_PROMPT}")
    if not 1 <= output_tokens <= MAX_OUTPUT:
        raise ValueError(f"output_tokens {output_tokens} outside 1..{MAX_OUTPUT}")


def oracle_generate(stepper: Stepper, prompt_ids: Sequence[int], output_tokens: int,
                    chunk: int = CHUNK) -> list[int]:
    """Reference greedy output for one request run alone."""
    validate_request(prompt_ids, output_tokens)
    stepper.reset()
    logits = None
    for start in range(0, len(prompt_ids), chunk):
        logits = stepper.forward(list(prompt_ids[start:start + chunk]))
    out: list[int] = []
    while True:
        token = greedy_token(logits)
        out.append(token)
        if len(out) == output_tokens:  # no forward after the last committed token
            return out
        logits = stepper.forward([token])


class HFStepper:
    """Single-request Transformers stepper with its own KV cache (DynamicCache)."""

    def __init__(self, model: Any, device: str = "cuda", full_logits: bool = True):
        # full_logits=True computes lm_head over every chunk position, the plain
        # `model(input_ids, past_key_values=...)` call. False passes logits_to_keep=1.
        # Both are kept because lm_head GEMM shape can change FP16 rounding; which one the
        # judge oracle uses is unknown until checked against an official canary.
        self.model = model
        self.device = device
        self.full_logits = full_logits
        self.cache = None
        self.length = 0

    def reset(self) -> None:
        self.cache = None
        self.length = 0

    def forward(self, token_ids: Sequence[int]) -> Any:
        import torch

        ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        kwargs: dict[str, Any] = dict(input_ids=ids, past_key_values=self.cache, use_cache=True)
        if not self.full_logits:
            kwargs["logits_to_keep"] = 1
        with torch.inference_mode():
            out = self.model(**kwargs)
        self.cache = out.past_key_values
        self.length += len(token_ids)
        return out.logits[0, -1]


def load_target(device: str = "cuda"):
    import torch

    return load_model(TARGET, TARGET_REVISION, device, torch.float16)


def load_model(name: str, revision: str, device: str, dtype: Any):
    from transformers import Qwen2ForCausalLM

    model = Qwen2ForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, attn_implementation="sdpa")
    return model.to(device).eval()


def run_oracle(model: Any, workloads: dict, device: str = "cuda", full_logits: bool = True,
               log: Callable[[str], None] = print) -> dict[str, dict[str, list[int]]]:
    """Reference tokens for every request of every workload, each run alone."""
    stepper = HFStepper(model, device, full_logits=full_logits)
    tokens: dict[str, dict[str, list[int]]] = {}
    for family, requests in workloads.items():
        tokens[family] = {}
        for req in requests:
            t0 = time.perf_counter()
            tokens[family][req["request_id"]] = oracle_generate(stepper, req["prompt_ids"], req["output_tokens"])
            log(f"{family}/{req['request_id']}: {len(req['prompt_ids'])} prompt -> "
                f"{req['output_tokens']} tokens in {time.perf_counter() - t0:.2f}s")
    return tokens


def oracle_document(tokens: dict, device: str, full_logits: bool, inputs: str) -> dict:
    import torch
    import transformers

    return {
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION,
            "chunk": CHUNK,
            "full_logits": full_logits,
        },
        "inputs": inputs,
        "token_ids": tokens,
    }


def write_json(path: Path, data: Any) -> None:
    """LF line endings on every OS, so files match byte-for-byte between Colab and Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--out", type=Path, default=Path("results/oracle-public.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--last-logits-only", action="store_true",
                        help="pass logits_to_keep=1 instead of computing logits for every position")
    args = parser.parse_args()

    model = load_target(args.device)
    full = not args.last_logits_only
    tokens = run_oracle(model, json.loads(args.inputs.read_text(encoding="utf-8")), args.device, full)
    write_json(args.out, oracle_document(tokens, args.device, full, str(args.inputs)))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
