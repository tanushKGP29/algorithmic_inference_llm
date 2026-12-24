# AGENTS.md — handoff for coding agents

Single source of context for any agent (Claude Code, Codex, Cursor, Copilot, …) working in this repo.
**Keep it current:** when you change project state, finish a task, or make a design decision, update
the "Current state", "Decisions log" and "Next steps" sections in the same commit.

Repo: https://github.com/tanushKGP29/algorithmic_inference_llm (branch `main`)
Event: IICPC Winter Hackathon'26 — challenge "Drafts on Two Clocks".
Authoritative specs (read before changing behavior): [problem-statement.md](problem-statement.md),
[evaluation.md](evaluation.md). If this file and those disagree, those win.

---

## 1. The task in one paragraph

Build an LLM inference engine for **one NVIDIA T4 (Colab)** serving **Qwen/Qwen2.5-1.5B, FP16**
(revision `8faed761d45a263340a0528343f099c05c9a4323`). Requests arrive over time; the engine streams
committed token IDs. Two latency clocks are scored: **TTFT** (arrival → first token) on the *Burst*
family and **worst inter-token gap of 4 steady streams** on the *Streaming Pressure* family.
Output must be **bit-exact greedy** w.r.t. an oracle. Optional draft model: Qwen/Qwen2.5-0.5B
(revision `060db6499f32faf8b98477b0a26969ef7d8b9987`).

## 2. Judge adapter contract (submission.py)

```python
make_engine(context, variant)  # variant in {"optimized", "ablation"}; return a FRESH engine each call
engine.step(arrivals: list[Request], emit: Callable[[str, int], None]) -> None
```
- `Request` = `{request_id: str, arrival_ms: float, prompt_ids: list[int] (1..768), output_tokens: int (1..64)}`.
- `context.target` (loaded `Qwen2ForCausalLM`, FP16, eval, CUDA — do not modify weights),
  `context.device == "cuda"`, `context.eos_id` (int), `context.max_active == 8`. Attribute access only.
- Driver calls `step` repeatedly; each request is delivered **once**; `arrivals` may be empty — the engine
  must keep making progress from its own state.
- `emit(request_id, int(token_id))` synchronously, **as soon as the token is host-ready**. Python `int`.
- Each request emits **exactly** `output_tokens` tokens. **EOS is an ordinary token** — never stop early.
- **At most 8 commits per request per `step` call.**
- At most 8 active requests; queue the excess.
- Fresh state per `make_engine` call: queue, KV cache, prefix cache all empty. Weights/compiled code may persist.

### Forbidden
Buffering ready tokens to game timing; identifying workloads/cohorts by request ID or arrival pattern;
reading future arrivals; reusing prompt-derived state across separate timed trials; emitting unverified
draft tokens. Allowed: scheduling by actual prompt length, observed queue and cache state; prefix reuse
within the current replay.

## 3. Correctness oracle (the thing that is easy to break)

Oracle = each request **alone**, prefill in **128-token chunks**, then decode one token per forward,
greedy argmax, **tie → lowest token ID** (`torch.argmax` returns the first max, which satisfies this).
First output token comes from the logits of the final prefill chunk; each committed token is fed to the
next decode forward. Reference uses PyTorch SDPA attention.

**Risk:** FP16 numerics depend on kernel/shape. Batching several requests into one forward, changing
prefill chunk size, or verifying k draft tokens at once can change rounding and flip a near-tie argmax.
One wrong token zeroes that trace's correctness *and* its latency points. Every mechanism must be
validated token-by-token against the baseline on many prompts (short, non-aligned, 768-long, repeated
prefixes, mixed output budgets) **on the T4**, not just locally.

Official check: [public-oracle.json](public-oracle.json) — one 16-token prompt → organizers' T4 tokens `[16, 13, 220, 16]`
(`python -m bench.run_all --stages canary`).
Synthetic check: [adapter-canary.json](adapter-canary.json) — logits rows → expected `[5, 2, 0, 7]`
(tie at row 2 → 2; EOS id 0 is emitted and generation continues).

## 4. Scoring (100 pts) — what to optimize

| Item | Pts | Rule |
|---|---|---|
| Exact output | 30 | per trace: fraction of exact requests, worst of 3 optimized runs; mean of 8 traces |
| Burst p95 TTFT | 20 | per trace `20*min(1, B/(2T))`; mean of 4 hidden traces |
| Pressure p95 worst gap | 20 | same formula over the 4 steady streams' max gaps |
| Report + experiment | 20 | rerunnable cmd, baseline/optimized/ablation on both public traces, mechanism↔counter, limits |
| Live check | 10 | fresh mini-trace exact + code walkthrough |

- B = judge baseline median, T = our optimized median (3 runs each). **2× faster than baseline = full
  points; parity = half.**
- Nearest-rank p95 = value at 1-based index `ceil(0.95*n)` (n=12 → max; n=4 → max).
- Latency only counts if: all requests exact in all 3 runs AND median makespan ≤ 125% of baseline;
  Pressure additionally needs median p95 TTFT (all requests) ≤ 125% of baseline.
- 90 s hard limit per replay. Crash/timeout/callback violation → 0 for that trace.

Hidden envelope: Burst 1–24 requests; Pressure 5–24 (4 steady at t=0, outputs 12–64); prompts 1–768;
outputs 1–64; integer release offsets 0–5000 ms; repeated/shared/near-matching prefixes possible.

## 5. Baseline (must be implemented exactly — it is also the report's "baseline" variant)

FIFO admission up to 8 active. Each step: (1) decode one token for every already-decoding request, in
admission order, one request per forward; (2) then one 128-token prefill chunk for the oldest request
still in prefill, one request per forward. Commit the first token from the final prefill chunk's logits.

## 6. Practice driver / experiment protocol (we must write this)

- Warmup per variant per workload: two requests at t=0 — 32× token 17 and 160× token 21, 3 output tokens each.
- Then fresh engine, `torch.cuda.reset_peak_memory_stats()`, start host monotonic clock.
- Before each `step`, pass all due arrivals in scheduled-time order (ties: fixture order). Timestamp each
  commit inside the `emit` callback. If no admitted/queued work remains, sleep until the next release.
  Stop after the step that completes every request's budget.
- Pressure: release the 4 `steady` requests at 0; hold the rest; **trigger** = first instant any steady
  stream commits its 4th token; release held requests at trigger + their `arrival_ms`. Driver strips `steady`
  before calling `step`.
- 3 trials × {baseline, optimized, ablation} × {burst, pressure}. Read `torch.cuda.max_memory_allocated()/2**20`.

### results/practice.json schema
```json
{
  "environment": {"gpu": "...", "torch": "...", "transformers": "...", "target_revision": "8faed761..."},
  "workloads": {
    "burst":    {"baseline": {"trials": [TRIAL, TRIAL, TRIAL]}, "optimized": {...}, "ablation": {...}},
    "pressure": {"baseline": {...}, "optimized": {...}, "ablation": {...}}
  }
}
TRIAL = {"peak_allocated_mib": float,
         "token_ids": {req_id: [int, ...]},
         "scheduled_arrival_ms": {req_id: float},
         "commit_ms": {req_id: [float, ...]}}   # ms since replay start
```

## 7. Required deliverables (judged commit layout)

```
README.md            install, ONE command reproducing results/practice.json, design entry points
submission.py        adapter exporting make_engine
requirements.txt     extra deps (may be empty) — at repo ROOT
report.pdf           3–5 pages, hand-typed by the team (agents: do NOT write the report prose)
results/practice.json
```
Report needs: exact-request fraction, makespan, Burst p95 TTFT, Pressure p95 TTFT + p95 worst gap,
peak MiB per variant; one win/regression explained via counter or trace; one failure mode; contributions
incl. AI-assisted coding disclosure. Repo must be public by the deadline; submit URL + commit SHA.

## 8. Environment & workflow

- **Official numbers only from a Colab T4**: torch `2.12.0+cu126`, torchvision `0.27.0+cu126`,
  transformers `5.15.1`, CUDA 12.6, compute capability 7.5 (no FlashAttention-2; SDPA uses
  mem-efficient/math backends). T4: 16 GB, ~320 GB/s, FP16 tensor cores.
- Setup on Colab: `python benchmark/setup_t4.py` (removes torchaudio, installs pins, asserts T4).
- The owner runs `colab.ipynb` **from VS Code attached to a remote Colab kernel**. Files written by the
  notebook (e.g. `/content/...`) live on the Colab VM, not the local disk. On Colab the repo is cloned to
  `/content/drafts-on-two-clocks`; after pushing, run `git -C /content/drafts-on-two-clocks pull`.
- Local machine: Windows 11, Python 3.14, RTX 4060 Laptop (not T4 → timings not reportable).
  `.venv/` (gitignored) has transformers 5.15.1 + tokenizers + CPU-only torch 2.15. Use it for CPU-only work:
  `.venv/Scripts/python benchmark/prepare_inputs.py --out public-inputs.json`.
- Line endings: `.gitattributes` forces LF. Python's `write_text` on Windows writes CRLF — normalize
  generated files to LF so they match Colab output byte-for-byte.

## 9. Repo map

| Path | What |
|---|---|
| `submission.py` | Judge adapter: `make_engine(ctx, "optimized"\|"ablation")` → `engine.variants.build_engine` |
| `engine/oracle.py` | Ground-truth oracle: `greedy_token`, model-agnostic `oracle_generate(stepper, …)`, `HFStepper` (single-request DynamicCache), CLI `python -m engine.oracle` → `results/oracle-public.json` |
| `tests/test_oracle.py` | Canary + tie-break + chunking + envelope tests; `python -m tests.test_oracle` (runs without torch) |
| `engine/baseline.py` | Reference engine per §5: `BaselineEngine(stepper_factory, max_active)`, one `HFStepper` (own KV cache) per request, `stats` counters |
| `engine/variants.py` | Registry `build_engine(context, variant)` for baseline/optimized/ablation (swap builders in `_BUILDERS`); `make_context(model)`; `engine_factory(ctx, v)` (optimized/ablation go through `submission.make_engine`) |
| `engine/check.py` | Untimed contract + exactness checker (`run_untimed`, `compare`); T4 CLI `python -m engine.check --variant X` vs `results/oracle-public.json` |
| `tests/test_baseline.py` | Fake-model tests: matches oracle under queueing/irregular releases, exact step schedule, checker catches violations |
| `bench/driver.py` | Timed replay per §6 (`replay(engine, requests, clock=, sleep=)`): due-release ordering, idle sleep, Pressure trigger, emit contract, 90 s limit. No torch; clock injectable |
| `bench/metrics.py` | evaluation.md metrics (nearest-rank p95 TTFT, makespan, steady worst-gap p95, exact fraction); `python -m bench.metrics results/practice.json` prints the table |
| `bench/run_practice.py` | T4 experiment: warmup + 3 fresh timed trials per variant/workload → `results/practice.json` (rewritten after each variant). `baseline` = engine/baseline.py; `optimized`/`ablation` = `submission.make_engine` |
| `bench/run_all.py` | **One-shot T4 session**: `python -m bench.run_all` = tests → oracle (compares with committed reference, writes `results/oracle-rerun.json`) → probe → untimed check of optimized/ablation (public + stress) → edge-case traces → practice (resumable). Logs to `results/run_all.log`, stage outcomes to `results/run_all-status.json` |
| `engine/lockstep.py` | **The mechanism.** `LockstepRunner.run(items)`: one walk over the layers for all decodes and prefill chunks; element-wise ops shared, linear/attention/RMSNorm-mean per item in the oracle's shapes |
| `engine/optimized.py` | `OptimizedEngine`: all decodes + prefill chunks within `PASS_BUDGET` in one lockstep pass per step; exact prefix reuse at chunk boundaries; `lockstep=False` is the ablation |
| `tests/test_optimized.py` | Fake-model tests: oracle equality under queueing/shared prefixes, every stream advances each step, prefix reuse counts, ablation differs only in forwards |
| `engine/batching.py` | Plain (left-padded) batched decode, **rejected**: flips a token on T4. Used only by the probe; `greedy_tokens` is used by lockstep |
| `bench/probe.py` | T4 probe (`run_all --stages probe` → `results/probe.json`): lockstep pass timings and bitwise logit comparison with the oracle path on 24 public + 24 stress prompts; plain batching via `configs=CONFIGS` |
| `bench/edge.py` | Edge-case exactness: 16 adversarial traces within the hidden envelope (1-token prompts, chunk boundaries, 24 at once, near-matching prefixes, budget 1, irregular arrivals, random) through the real driver, simulated and real clock, tokens + bitwise logits vs the oracle. T4: `run_all --stages edge` → `results/edge.json`; CPU logic run: `python -m bench.edge --cpu` |
| `tests/test_edge.py` | Fake-model run of the full-size edge traces; also checks that three deliberately broken engines are caught |
| `results/practice.json`, `results/t4-2026-12-19.log` | Full 3-variant practice run and log excerpt at commit ce547fe |
| `results/t4-2026-12-24.log` | T4 official canary run at commit f582890: all 6 paths exact |
| `results/edge.json`, `results/t4-2026-12-20.log` | T4 edge-case run at commit e40cdc9: all exact, bitwise equal |
| `results/t4-2026-12-18.log` | T4 evidence: baseline timings, plain-batching speed and its token flip |
| `report/make_figures.py`, `report/figures/` | Report charts (PNG + PDF) and counters, drawn only from `results/`; needs matplotlib |
| `report/notes.md` | Facts, tables, step walkthrough and live-check practice for the team to write `report.pdf` from (not report text) |
| `bench/canary.py` | Official canary (`public-oracle.json`): both oracle modes, every variant alone, and optimized sharing passes with the Burst requests must give its 4 tokens. T4: `run_all --stages canary` (or `python -m bench.canary`) |
| `tests/test_canary.py` | Canary file is valid and for our target; a wrong, short or crashing path fails; engine path alone and in company (fake model) |
| `tests/test_submission.py` | Adapter builds fresh engines for both variants, rejects others (no torch) |
| `tests/test_real_model.py` | CPU real-model checks with Qwen2.5-0.5B FP32: cached chunked path == one no-cache full forward; baseline/submission/last-logits-only == oracle. `python -m tests.test_real_model` (~3 min) |
| `tests/test_driver.py` | Simulated-clock tests: release order, idle wait, trigger timing, timeout, contract, metric formulas |
| `public-workloads.json` | Practice traces (text records, lengths, offsets, `steady` flags) |
| `public-inputs.json` | Tokenized practice traces (generated; convenience copy). LF sha256 `ea026d4b…54f25` |
| `benchmark/prepare_inputs.py` | Tokenizes workloads with the pinned tokenizer (no special tokens; repeat+truncate) |
| `benchmark/setup_t4.py`, `requirements*.txt` | Colab environment pins + verification |
| `colab.ipynb` | Organizer notebook (cell 1 was changed locally to `git clone` this repo; not committed) |
| `adapter-canary.json` | Synthetic correctness fixture |
| `public-oracle.json` | Official Qwen canary from the organizers (Colab T4, torch 2.12.0+cu126, transformers 5.15.1); byte-identical to the file supplied |
| `problem-statement.*`, `evaluation.*` | Organizer specs (md = pdf) |

## 10. Current state (update me)

- 2026-12-05: Kit committed and pushed. `public-inputs.json` generated locally and committed.
  Colab T4 environment set up and verified via notebook cells 1–3.
- 2026-12-05: Oracle written (`engine/oracle.py`). On Colab T4: all tests pass (incl. torch fp16/fp32
  tie-break on CUDA); oracle ran on all 24 public requests in both logits modes → **identical tokens**.
  `results/oracle-public.json` (full-logits mode) committed as the reference tokens; decoded text checked coherent.
- Observed (oracle, unbatched HF, T4): ~35 ms per forward for BOTH a 1-token decode and a 128-token
  prefill chunk → per-forward Python/launch overhead dominates (weights-read floor ≈ 10 ms).
- 2026-12-06: Baseline engine + contract checker written. On T4: tests pass and `engine.check --variant
  baseline` is **12/12 exact on both public traces, both release patterns**. Counters (untimed):
  burst 60 steps / 30 prefill fwd (3840 tok) / 276 decode fwd / 288 commits;
  pressure 67 steps / 52 prefill fwd (6656 tok) / 308 decode fwd / 320 commits.
- 2026-12-13: Practice driver + metrics + experiment runner written (`bench/`); simulated-clock tests pass
  and a simulated end-to-end run on public inputs gives the same step counts as the T4 (60 / 67).
  **Not yet run on T4** — next: `python -m bench.run_practice --variants baseline`.
- 2026-12-13: `submission.py` wired (both variants = reference engine for now); one-shot runner
  `bench/run_all.py`; stages refactored into callable functions (`run_oracle`, `check_engine`,
  `run_experiment`). Local `.venv` now also has **CPU torch 2.15** (Colab is 2.12). CPU real-model test
  with Qwen2.5-0.5B passes all 4 checks; an injected KV-cache bug is caught by the full-forward check.
  T4 quota exhausted at that point — next T4 session: `python -m bench.run_all`.
- 2026-12-16: T4 quota is back. Batched decode primitive + probe written; exact on CPU (FP32, 0.5B) with
  mixed KV lengths. **FP16 exactness and speed on T4 not measured yet.** Run on T4:
  `python -m bench.run_all --stages practice --variants baseline`, then `--stages probe`.
- 2026-12-18 (T4, `results/t4-2026-12-18.log`): baseline medians: **Burst p95 TTFT 8617 ms** (makespan 11999),
  **Pressure p95 worst gap 430 ms** (p95 TTFT 12536, makespan 13965), all exact. Full points need ≤ 4308 / ≤ 215 ms.
  One decode: 44 ms, of which the GPU is busy ~19. Plain batch of 8: 43 ms, but 1 flip in 1376 positions
  (stress prompt x5, exact FP16 tie).
- 2026-12-18: Optimized engine (lockstep passes + prefix reuse) and ablation written and wired into
  `submission.py`. All CPU tests pass. **Not yet run on T4**: bitwise exactness and speed unverified there.
  Next: `python -m bench.run_all --stages tests,probe,check,practice`.
- 2026-12-19 (T4, commit ce547fe, `results/t4-2026-12-19.log`, `results/practice.json`): lockstep is **bitwise
  exact** (1376/1376 positions, 48 prompts) and every variant is exact on all traces. Medians baseline →
  optimized (ablation): Burst p95 TTFT 9902 → **4716** (10957) ms = 2.10×; Pressure p95 worst gap 504 → **255**
  (635) ms = 1.98×; makespan and TTFT guards pass easily. Optimized passes are limited by CPU launch time
  (~30 + 19 ms per item; 8 items: 185 ms launch, 132–140 ms GPU busy).
- Simulation with these costs on 32 random envelope traces: ~19.8 Burst / ~19.1 Pressure points on average.
- 2026-12-20: Edge-case suite written (`bench/edge.py`). CPU run with the real 0.5B model (FP32, outputs capped at 5,
  12 traces, 190 requests, 798 tokens, optimized, simulated clock): all tokens exact. The T4 stage was rehearsed end to end with a tiny
  random model. `practice.json` is still valid (engine code unchanged).
- 2026-12-20 (T4, commit e40cdc9, `results/edge.json`, `results/t4-2026-12-20.log`): **edge cases pass on the 1.5B FP16 target.**
  16 traces, 252 requests, 6762 tokens, simulated and real clock: all exact, 6752/6752 compared logits rows bitwise equal (the other
  10 tokens came from prefix reuse). Longest timed replay: 43.8 s of the 90 s limit (24 requests of 768 + 64 tokens at t=0).
- 2026-12-20: Root `README.md` (ours, replaces the organizer's) and empty `requirements.txt` written.
- 2026-12-21: Report material prepared in `report/`. Finding: the schedule is identical in all runs, but the worst Pressure gap
  falls on a different token each run (slow stretches, cause unknown). Per-token medians over the 3 runs give a typical gap of
  299 → 169 ms and a worst of 376 → 213 ms, both 1.77×, against 1.98× for the headline metric.
- 2026-12-24: Organizers supplied the official Qwen canary; committed as `public-oracle.json` (prompt decodes to "Read these notes
  from the materials room and continue the inventory in the same format.\n", tokens decode to `1`, `.`, ` `, `1`). `canary` stage
  added to `run_all` (`bench/canary.py`). CPU plumbing run with 0.5B FP32: all 6 paths agree with that model's oracle.
- 2026-12-24 (T4, commit f582890, `results/t4-2026-12-24.log`): **official canary passes on every path** — both oracle modes,
  baseline, optimized and ablation alone, and optimized sharing passes with the 12 Burst requests all give `[16, 13, 220, 16]`.
  Both oracle modes agree, so the canary does not tell which logits mode the judge uses (our engines match either way).
- **Not started:** `report.pdf` (written by the team).

## 11. Decisions log (append; newest last)

- Handoff lives in `AGENTS.md`; `CLAUDE.md` imports it. Do not fork context into other files.
- Organizer `README.md` was replaced by our own (kit docs stay as `*.md` specs). Its results table is copied from
  `results/practice.json`: update both together.
- Oracle tie-break is explicit (first index equal to the max, compared in the logits' own dtype — FP16
  ties happen), not reliant on `torch.argmax` semantics. Oracle never forwards after the last token.
- Oracle default computes logits for every chunk position (plain `model(input_ids, past_key_values)`);
  `--last-logits-only` uses `logits_to_keep=1`. Unknown which the judge uses; lm_head GEMM shape may
  change FP16 rounding. Compare both on T4 and against the official Qwen canary when it is supplied.
- Oracle leaves torch matmul/SDPA backend flags at defaults (assumed to match the judge).
- 2026-12-05: full-logits vs `logits_to_keep=1` agreed on all 24 public requests on T4. Engine may use
  `logits_to_keep=1` (saves ~30 GFLOP + ~39 MB per prefill chunk), but keep re-checking on wider tests
  (24 requests can't rule out rare near-ties); oracle default stays full logits.
- Baseline admits only at the start of a step (slots freed mid-step refill next step); requests that get
  their first token in a step's prefill start decoding next step. Spec is silent on admission timing.
  Baseline uses full logits per chunk (identical to the oracle).
- Practice JSON: each variant object holds the required `trials` plus an extra `diagnostics` list
  (trigger_ms, steps, idle_waits, wall_ms, delivered_order, engine_stats) for the report's
  mechanism↔counter evidence. Trials themselves contain only the four schema fields.
- Driver decides "no work left" from its own view (delivered requests with tokens outstanding), not engine
  internals, so it works for any adapter. Engine is constructed before the clock starts.
- Exact fraction in the summary is measured against `results/oracle-public.json` (falls back to the
  first baseline trial); the minimum over trials is reported, as the judge does.
- Plain batched decode rejected: different GEMM shapes shift FP16 logits by up to 0.047 and 1–2% of positions
  have a top-2 gap that small. Lockstep keeps per-item shapes instead, trading some GPU time for exactness.
- Final prefill chunk computes logits for the whole chunk (oracle's lm_head shape); other chunks skip lm_head.
- `PASS_BUDGET = 8` came from a simulation; re-simulated with the measured launch cost (~19 ms per item) it is
  still as good as 6 or 10 within noise.
- The ablation is slower than the baseline (unshared lockstep passes of one item cost more launch time than a
  Transformers forward, and it runs more chunks per step). Worth explaining in the report.
- Any change to engine/, submission.py or the driver invalidates `results/practice.json`: rerun it on the T4.
- Edge traces live in `bench/`, not `engine/`, so adding or changing them does not invalidate `practice.json`.
  The edge stage checks only `optimized` (the variant the judge scores).
- If lockstep turns out inexact on T4, set `optimized` to `_reference` in `engine/variants.py` (parity, 50/70).
- `run_all` never overwrites the committed `results/oracle-public.json`; reruns go to `oracle-rerun.json`.
- `--resume` only keeps trials whose environment and `code_fingerprint` (engine/, submission.py, driver)
  match, so results of an older engine are never mixed with a newer one.
- Baseline timings from the 2026-12-16 session are provisional targets. The final practice.json must
  come from one run of all three variants on the final code.
- Official canary lives in `bench/` and `public-oracle.json`, outside the fingerprint, so it does not invalidate `practice.json`.
  If the T4 shows the oracle's two logits modes disagree on it, the one that matches is the judge's: make it the oracle default.
- 2026-12-24: Commit messages rewritten to drop co-author trailers, so every earlier commit ID changed (contents, authors and
  dates did not). IDs quoted in this file and in the logs were updated. Existing clones need `git fetch` and
  `git reset --hard origin/main`.
- Getting files off Colab: the Colab extension (0.9.7) has `Download...` in its server file view. To release
  the GPU: command palette → `Colab: Remove Server`.
- Per-forward overhead (~25 ms of ~35 ms) is the main cost → static KV cache + CUDA graphs is the
  leading optimization candidate (same math as oracle; verify exactness on T4).

## 12. Next steps (proposed)

0. ~~Run the oracle on T4 (both modes), commit reference tokens~~ done.
1. ~~Baseline engine per §5~~ written; confirm on T4 with `python -m engine.check --variant baseline`.
2. ~~Practice driver per §6~~ written; run on T4: `python -m bench.run_practice --variants baseline`.
3. ~~T4 session with optimized and ablation~~ done, exact and ~2×.
4. Optional: cut per-item launch cost in `engine/lockstep.py` (e.g. calling SDPA directly with the same inputs, writing
   addmm results into the joined tensor instead of `cat`). Not adding biases separately: `F.linear` fuses the bias into
   addmm, so splitting it changes rounding. ≤ 15 ms per item should give a safe margin above 2×. Profile first; needs a
   new T4 run of probe, check, edge and practice.
4a. ~~Run the official canary on the T4~~ done, all paths exact.
5. ~~Root `README.md` with the one reproduce command; root `requirements.txt`~~ done.
6. `report.pdf` (team's own words; agents may supply tables and charts). Then make the repo public and submit URL + SHA.

## 13. Conventions for agents

- Never commit `.venv/`, model weights, HF caches, or secrets. Don't commit `colab.ipynb` output noise.
- Commit/push only when the user asks. Small, descriptive commits.
- No `Co-Authored-By` trailers for AI tools in commit messages (owner's choice). AI assistance is disclosed in the report.
- Every engine change: run the exactness check vs. baseline before discussing timings.
- Do not infer workload identity from request IDs or timing patterns (rule violation).
- Don't write the report narrative for the team — it must be their own words; agents may produce tables/plots/data.
