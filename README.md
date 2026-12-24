# Drafts on Two Clocks: lockstep inference on one T4

A local inference engine for Qwen2.5-1.5B (FP16) on a single Colab NVIDIA T4, built for the IICPC Winter Hackathon'26.
It serves up to eight requests at once and shortens both the wait for a first token and the stalls in running
streams, while producing exactly the tokens that each request would get if it ran alone.

The design, measurements and analysis are written up in [report.pdf](report.pdf).

## Reproduce the results

Select a Colab **T4** runtime, then run:

```bash
git clone https://github.com/tanushKGP29/algorithmic_inference_llm.git /content/drafts-on-two-clocks
cd /content/drafts-on-two-clocks
python benchmark/setup_t4.py
```

In a notebook, prefix shell commands with `!` and use `%cd` to change directory. `setup_t4.py` installs the pinned
PyTorch 2.12.0+cu126 and Transformers 5.15.1 and stops if the GPU is not a T4. There are no other dependencies, so
[requirements.txt](requirements.txt) is empty.

**This one command reproduces [results/practice.json](results/practice.json):**

```bash
python -m bench.run_practice
```

It runs baseline, optimized and ablation three times on both public workloads, checks every token against the
oracle, overwrites `results/practice.json` and prints the table below. The replays take about five minutes. The first
run also downloads the model (about 3 GB).

To reproduce a single comparison without touching the committed file:

```bash
python -m bench.run_practice --workloads burst --out results/burst-rerun.json
```

## Results

Medians of three runs on a Colab T4. Every request matched the oracle in every run.

| Workload | Metric | Baseline | Optimized | Ablation |
|---|---|---:|---:|---:|
| Burst | p95 time to first token (ms) | 9902 | **4716** | 10957 |
| Burst | makespan (ms) | 13795 | 8310 | 16859 |
| Burst | peak allocated GPU memory (MiB) | 3071 | 3294 | 3240 |
| Pressure | p95 worst token gap of the steady streams (ms) | 504 | **255** | 635 |
| Pressure | p95 time to first token (ms) | 14697 | 7907 | 17536 |
| Pressure | makespan (ms) | 16501 | 9661 | 20336 |
| Pressure | peak allocated GPU memory (MiB) | 3081 | 3701 | 3646 |

Colab machines vary between sessions, so compare variants within one run rather than absolute times across runs.

## How it works

On the T4, launching one forward pass from Python takes longer than the GPU needs to compute it, so one forward per
request leaves the GPU partly idle. Ordinary batching would fix that, but it changes the matrix shapes and therefore
the FP16 rounding. In our measurements it changed one token in 1,376.

1. **Lockstep pass** ([engine/lockstep.py](engine/lockstep.py)). One walk over the model's layers serves every request.
   Operations whose rounding depends on tensor shape (linear layers, attention, the mean inside RMSNorm) run once per
   request, in the same shapes as when that request runs alone. Element-wise operations are shared.
2. **Scheduler** ([engine/optimized.py](engine/optimized.py)). Each step gives every running stream one token and adds
   128-token prefill chunks while they fit a fixed budget. At least one chunk runs whenever a prompt is waiting.
3. **Exact prefix reuse** (same file). Prompts that agree up to a 128-token boundary, or are identical, share the KV
   state already computed in the current replay. Nothing is kept between replays.

The **ablation** keeps the same schedule and prefix reuse but gives each request its own pass, which isolates the effect
of sharing one. The **baseline** ([engine/baseline.py](engine/baseline.py)) is the target-only engine from the
[problem statement](problem-statement.md).

## Where to start reading

| File | Purpose |
|---|---|
| [submission.py](submission.py) | Judge adapter: `make_engine(context, variant)` |
| [engine/variants.py](engine/variants.py) | What `baseline`, `optimized` and `ablation` are built from |
| [engine/optimized.py](engine/optimized.py) | One engine step, from admission to emitted tokens |
| [engine/lockstep.py](engine/lockstep.py) | The shared pass and each request's KV state |
| [engine/oracle.py](engine/oracle.py) | Ground truth: each request alone, 128-token chunks, lowest ID wins ties |
| [bench/driver.py](bench/driver.py) | Timed replay: arrivals, Pressure trigger, commit timestamps, callback checks |
| [bench/metrics.py](bench/metrics.py) | Metrics computed from the raw JSON |

In `results/practice.json`, each variant also has a `diagnostics` list with step counts and engine counters.

## Check correctness

```bash
python -m bench.run_all --stages tests        # unit tests, about 15 s
python -m bench.run_all --stages canary       # T4: the organizers' official canary through every token path
python -m bench.run_all --stages probe,check  # T4: logits bit for bit, then both submitted variants
python -m bench.run_all --stages edge         # T4: 16 edge-case traces, about 11 minutes
```

The edge cases cover 1-token prompts, lengths around every 128-token boundary, 24 requests at once, near-matching
prefixes and irregular arrivals. On the T4, all 252 requests matched the oracle and all 6,752 logits rows compared were
bitwise equal ([results/edge.json](results/edge.json), [log](results/t4-2026-12-20.log)).

## Challenge material

The organizers supplied the [problem statement](problem-statement.md), [scoring rules](evaluation.md),
[public workloads](public-workloads.json), [token example](adapter-canary.json), the [official Qwen canary](public-oracle.json) and the setup scripts in
[benchmark/](benchmark/). `public-inputs.json` holds the tokenized workloads. To regenerate it:

```bash
python benchmark/prepare_inputs.py --out public-inputs.json
```
