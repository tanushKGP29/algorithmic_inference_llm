"""Oracle checks. Run with `python -m tests.test_oracle` (or pytest). No torch or GPU needed;
torch-specific checks run only when torch is installed."""
from __future__ import annotations

import json
from pathlib import Path

from engine.oracle import CHUNK, greedy_token, oracle_generate

ROOT = Path(__file__).resolve().parents[1]


class ScriptedStepper:
    """Fake model. Returns rows[k] for the k-th position after the prompt (k=0 is the prompt's
    last position) and records every forward call so chunking can be checked."""

    def __init__(self, prompt_len: int, rows):
        self.prompt_len = prompt_len
        self.rows = rows
        self.calls: list[list[int]] = []
        self.length = 0

    def reset(self) -> None:
        self.calls.clear()
        self.length = 0

    def forward(self, token_ids):
        self.calls.append(list(token_ids))
        self.length += len(token_ids)
        k = self.length - self.prompt_len
        if k < 0:
            return [float("nan")]  # mid-prompt logits must never be used
        return self.rows[k]


def test_adapter_canary():
    canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
    req = canary["request"]
    stepper = ScriptedStepper(len(req["prompt_ids"]), canary["next_token_logits"])
    out = oracle_generate(stepper, req["prompt_ids"], req["output_tokens"])
    assert out == canary["expected_token_ids"], out
    assert canary["eos_id"] in out and out[-1] != canary["eos_id"], "EOS must not end the request"
    # prompt in one chunk, then one decode per committed token except the last
    assert stepper.calls == [req["prompt_ids"], [5], [2], [0]], stepper.calls


def test_tie_breaks_to_lowest_id():
    assert greedy_token([0, 0, 4, 0, 0, 0, 4, 0]) == 2
    assert greedy_token([7, 7, 7]) == 0
    assert greedy_token([-1.0, -0.5, -0.5]) == 1


def test_chunking_and_budget():
    for prompt_len, outputs, chunks in [(1, 1, [1]), (128, 3, [128]), (129, 2, [128, 1]),
                                        (300, 5, [128, 128, 44]), (768, 64, [128] * 6)]:
        prompt = [(i * 7) % 50 for i in range(prompt_len)]
        rows = [[1.0 if j == (k % 5) else 0.0 for j in range(8)] for k in range(outputs)]
        stepper = ScriptedStepper(prompt_len, rows)
        out = oracle_generate(stepper, prompt, outputs, chunk=CHUNK)
        assert len(out) == outputs
        assert [len(c) for c in stepper.calls[:len(chunks)]] == chunks
        assert sum(len(c) for c in stepper.calls[:len(chunks)]) == prompt_len
        assert [c for c in stepper.calls[len(chunks):]] == [[t] for t in out[:-1]]


def test_rejects_out_of_envelope():
    for prompt, n in [([], 1), ([1] * 769, 1), ([1], 0), ([1], 65)]:
        try:
            oracle_generate(ScriptedStepper(len(prompt), [[0]]), prompt, n)
        except ValueError:
            continue
        raise AssertionError(f"accepted prompt_len={len(prompt)} output_tokens={n}")


def test_torch_tie_break():
    try:
        import torch
    except ImportError:
        print("  (torch not installed, skipped)")
        return
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        for dtype in (torch.float16, torch.float32):
            row = torch.tensor([0, 0, 4, 0, 0, 0, 4, 0], dtype=dtype, device=device)
            assert greedy_token(row) == 2
            big = torch.zeros(151936, dtype=dtype, device=device)
            big[[90000, 5, 151935]] = 3.0
            assert greedy_token(big) == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
