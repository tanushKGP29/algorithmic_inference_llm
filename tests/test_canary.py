"""Official canary plumbing without model weights. Run with `python -m tests.test_canary` (no torch needed)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from bench.canary import CANARY, check_paths, engine_path, load_canary
from engine.optimized import OptimizedEngine
from tests.test_baseline import make_request
from tests.test_optimized import FakeRunner, expected


def test_official_file_is_valid():
    doc = load_canary()
    assert doc["expected_token_ids"] == [16, 13, 220, 16]
    assert len(doc["request"]["prompt_ids"]) == 16 and doc["request"]["output_tokens"] == 4


def test_rejects_a_canary_for_another_model():
    doc = json.loads(CANARY.read_text(encoding="utf-8"))
    for key, value in (("revision", "0" * 40), ("target", "Qwen/Qwen2.5-0.5B")):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "canary.json"
            path.write_text(json.dumps({**doc, key: value}), encoding="utf-8")
            try:
                load_canary(path)
            except ValueError:
                continue
            raise AssertionError(f"accepted a canary with {key}={value}")


def test_any_wrong_or_crashing_path_fails_the_check():
    request, want = load_canary()["request"], [16, 13, 220, 16]

    def crash(_):
        raise RuntimeError("boom")

    lines: list[str] = []
    assert check_paths(request, want, {"good": lambda r: list(want)}, lines.append)
    assert not check_paths(request, want, {"good": lambda r: list(want), "flip": lambda r: [16, 13, 220, 17]},
                           lines.append)
    assert not check_paths(request, want, {"good": lambda r: list(want), "crash": crash}, lines.append)
    assert not check_paths(request, want, {"short": lambda r: want[:3]}, lines.append)
    assert any("DIFFERS" in line for line in lines) and any("CRASHED" in line for line in lines)


def test_engine_path_alone_and_in_company():
    request = load_canary()["request"]
    company = [make_request(f"b{i}", length, 8, i) for i, length in enumerate([700, 1, 128, 129, 300, 768] * 2)]
    want = expected([request])[request["request_id"]]
    for others in ([], company):
        for lockstep in (True, False):
            run = engine_path(lambda: OptimizedEngine(FakeRunner(), lockstep=lockstep), others)
            assert run(request) == want


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
