# Report notes for the team

These are facts, figures and prompts to write from. **Don't paste sentences from here into the report**: the rules
require the narrative and interpretation to be your own writing, and the judges will ask you to explain it live.

The report is 3–5 pages with five sections. Unless noted, numbers are medians of three T4 runs from
[practice.json](../results/practice.json). `python report/make_figures.py` redraws the figures and prints the counters.

---

## First, understand one engine step

Everything else follows from this. The code is `OptimizedEngine.step` in [optimized.py](../engine/optimized.py).

1. **Admit.** New requests join a queue. Up to 8 are active at once, in arrival order.
2. **Plan one pass.** Every request that is already streaming gets one token (cost 1 each). Then 128-token prompt
   chunks are added (cost 2 each) while the total stays within 8. If any prompt is waiting, at least one chunk always
   goes in, even over the limit.
3. **Run the pass.** All that work goes through the model's 28 layers together ([lockstep.py](../engine/lockstep.py)).
4. **Emit.** Every token from the pass is sent out immediately.

### Real steps from the Pressure trace (optimized, run 2)

| Step | Starts at | What was in the pass | Cost | Took | Why |
|---:|---:|---|---:|---:|---|
| 1 | 0 ms | 4 chunks: s0–s3 | 8 | 144 ms | all four steady prompts fit, so all four start together |
| 4 | 356 ms | 4 tokens | 4 | 105 ms | this is token 4 of the steady streams, so it triggers the long prompts |
| 5 | 462 ms | 4 tokens + 2 chunks (p0, p1) | 8 | 151 ms | the limit leaves room for exactly two chunks |
| 11 | 1319 ms | 6 tokens + 1 chunk (p2) | 8 | 163 ms | p0 and p1 now stream too, so only one chunk fits |

The steady streams got a token in every one of these steps. That is how the engine protects the second clock.

### What makes it exact
Adding numbers in a different order changes FP16 rounding, and the GPU's order depends on the matrix shape. So the
operations that depend on shape (linear layers, attention, the mean inside RMSNorm) run separately for each request,
in the same shape as when that request runs alone. Only element-wise operations, such as additions and activations,
are done jointly.

### Who owns the cache
- Each active request has its own `KVState`. Cached tensors are never changed in place: a new token creates new ones.
- So a finished prompt chunk can be saved and shared safely. It is looked up by **all** the tokens before it.
- The saved chunks belong to one engine object. A new replay gets a new engine, so nothing carries over.

---

## 1. Hypothesis

The brief asks: what trade-off did you optimize, and what did you expect on each workload? Only what was known or
expected **before** measuring belongs here. Results go in sections 3 and 4.

**What was known before building it** (all from one session, the [18 December log](../results/t4-2026-12-18.log))

| One Transformers forward | Total | GPU busy |
|---|---:|---:|
| Decode 1 token | 44.5 ms | 18.6 ms |
| Prefill a 128-token chunk, logits for every position | 50.8 ms | 28.8 ms |
| Plain batch of 8 decodes | 42.7 ms | 29.9 ms |

- A chunk holds 128 times the tokens of a decode but costs only about 14% more (50.8 / 44.5), so cost is mostly per forward.
- The baseline runs at most **8 forwards per step**, because only 8 requests can be active: 8 decodes, or 7 decodes and
  1 chunk. The baseline computes logits for every chunk position, like the oracle. A full step therefore takes about
  360 ms (356 or 362 ms).
- Don't quote the 35 ms per forward from 5 December: it is from a different session, and sessions differ.

**The trade-offs**
- *Exact output against using the GPU fully (the main one).* Plain batching ran 8 decodes in the time of one, but changed
  1 token in 1,376. A wrong token makes that request inexact, so the trace loses that request's share of the exactness
  points and all of its latency points. Lockstep keeps each request's matrix work in its own shape, so a pass was expected
  to cost more than one forward but much less than one forward per request.
- *First-token time against the gap between tokens.* More prompt chunks per step means earlier first tokens but longer
  steps. The budget: a streaming token costs 1, a chunk costs 2, at most 8 per step, and at least one chunk while a
  prompt waits.
- *Memory against recomputation* (if you mention it): finished prompt chunks are kept so a matching prompt can skip them.
  Don't claim an expected memory cost unless someone expected one at the time.

**What the reasoning predicts**
- *Burst.* First-token time is mostly waiting behind other prompts. The baseline prefills one chunk per step, and each
  decode forward makes that step longer. A shared pass prefills several chunks at once and keeps steps short.
- *Pressure.* The worst gap is the longest step while the steady streams decode. Against a baseline step of about 360 ms,
  2× needs a full shared pass of about 180 ms or less, and that pass cost was unknown before the T4 run.
- *Ablation.* The same engine without the shared pass, to test whether sharing causes the gain.

**Whose expectation it was.** On 18 December, before the shared pass first ran on the T4, an AI-assisted simulation
forecast **at least 2×** on both public traces (full speed points), nearly full points on 32 random traces, the ablation
at about baseline speed, and only a small gain from prefix reuse. It relied on a **guessed** pass cost, and the repo
does not record the guessed value. Present it as that, not as your team's prediction. Then say in your own words which
parts of the reasoning your team followed or agreed with.

**Questions to answer yourselves**
- Did your team expect Burst or Pressure to gain more, or did you take the forecast as it was?
- What did you expect to limit the gain?
- Did you consider the draft model? Checking several drafted tokens in one forward changes matrix shapes, the same
  exactness risk as plain batching.

## 2. Design

Use the step walkthrough above, and point to `engine/optimized.py`, `engine/lockstep.py` and `engine/oracle.py`.

**Evidence that the output is exact**

| Check on the T4 | Result |
|---|---|
| Public traces, 3 variants × 3 runs | every request exact |
| Logits compared bit for bit, 48 prompts | 1,376 of 1,376 identical |
| 16 edge-case traces, 252 requests | every request exact; 6,752 of 6,752 compared logits rows identical |
| Organizers' official canary ([log](../results/t4-2026-12-24.log)) | `[16, 13, 220, 16]` on all 6 paths: oracle in both logits modes, each variant alone, optimized sharing passes with 12 Burst requests |

The canary is the only check against the organizers' own reference rather than ours.

## 3. Measurements

Every variant had an exact-request fraction of 1.0 in every run.

| Workload | Metric | Baseline | Optimized | Ablation |
|---|---|---:|---:|---:|
| Burst | p95 time to first token (ms) | 9,902 | 4,716 | 10,957 |
| Burst | makespan (ms) | 13,795 | 8,310 | 16,859 |
| Burst | peak memory (MiB) | 3,071 | 3,294 | 3,240 |
| Pressure | p95 worst gap (ms) | 504 | 255 | 635 |
| Pressure | p95 time to first token (ms) | 14,697 | 7,907 | 17,536 |
| Pressure | makespan (ms) | 16,501 | 9,661 | 20,336 |
| Pressure | peak memory (MiB) | 3,081 | 3,701 | 3,646 |

Speedups: 2.10× on Burst p95 time to first token, 1.98× on Pressure p95 worst gap.

![Headline results](figures/fig1-headline.png)
*Figure 1. Bars are medians; dots are the three runs.*

The rules also ask for a link to the raw JSON in this section.

**Counters** (identical in all three runs of each variant)

| | Burst baseline | Burst optimized | Burst ablation | Pressure baseline | Pressure optimized | Pressure ablation |
|---|---:|---:|---:|---:|---:|---:|
| Engine steps | 60 | 51 | 51 | 67 | 62 | 62 |
| Forward passes | 306 | 51 | 300 | 360 | 62 | 356 |
| Time per step (ms) | 230 | 163 | 331 | 246 | 156 | 328 |
| Time per forward (ms) | 45 | 163 | 56 | 46 | 156 | 57 |
| Prompt tokens computed | 3,840 | 3,072 | 3,072 | 6,656 | 6,144 | 6,144 |
| Prompt tokens reused | – | 768 | 768 | – | 512 | 512 |

The two "time per" rows are total replay time divided by the count.

## 4. Analysis

You need one win or regression explained with a counter or trace, and one failure or limit. Pick the ones you can
explain best. The first two fit together well.

### A. Win: sharing the pass (recommended)
- Optimized and ablation do the same work in the same 51 Burst steps. The ablation needs 300 forwards, optimized needs 51.
- Time per step falls from 331 to 163 ms. Only pass sharing differs, so sharing explains the gap.
- It isn't free: an 8-request pass takes 185 ms, not 51 ms. Eight separate forwards would take roughly 280–340 ms
  (34.5–42.2 ms each in the same session).

![Cost of one pass](figures/fig4-pass-cost.png)
*Figure 4. One lockstep pass giving each request one token. Source: [19 December log](../results/t4-2026-12-19.log).*

### B. Regression: the ablation is slower than the baseline
- It runs slightly **fewer** forwards (300 against 306 on Burst) and reuses prefixes, yet takes 22% longer.
- Each forward costs more: 56 ms against 45 ms. Our pass code has extra per-request work, which only pays off when
  several requests share it. Measured alone, one request took 51 ms in our code and 34.5–42.2 ms in Transformers.
- Lesson: the better schedule and prefix reuse did not beat the baseline without sharing.
- The 18 December forecast put the ablation at about baseline speed, so this is a prediction that turned out wrong.

### Why Pressure landed at about 2× (supports A or D)
- The 19 December probe gives a pass cost of about **30 ms plus 19 ms per request**: 51 ms for one request, 108 ms for
  four, 185 ms for eight. The GPU is busy for 132 of those 185 ms ([19 December log](../results/t4-2026-12-19.log)).
- A full pass of 8 requests (or 7 plus a chunk) therefore takes about 185 ms, against about 368 ms for a full baseline
  step in the same session (8 forwards × 46 ms): 368 / 185 ≈ 1.99×. That is why the Pressure gap sits right at the 2× line rather than above it.
- Smaller passes are faster: Pressure step 5 had 6 requests (4 tokens and 2 chunks) and took 151 ms.

### C. Regression: the first requests wait longer
Tokens leave only when the whole pass ends, so an early request now waits for its neighbours' chunks.

| Burst request | Baseline (ms) | Optimized (ms) |
|---|---:|---:|
| b0 | 53 | 132 |
| b1 | 387 | 497 |
| b2 | 886 | 497 |
| b3 | 1,242 | 243 |
| b11 (last) | 9,902 | 4,716 |

In Burst step 1 the pass held four chunks (b0–b3), and b0 could not be answered until all four were done. It is a good
trade here, because p95 is set by the slowest requests.

![Time to first token per request](figures/fig3-burst-ttft.png)
*Figure 3. Medians of three runs.*

### D. Limit: the worst gap is partly machine noise
- The schedule was identical in all three runs, but steady stream s0's worst gap came at token 8, then 24, then 39.
- In each run, a stretch of several tokens was slower than the same tokens in the other runs. We did **not** find the cause.
- Taking the median of the three runs at each token removes most of it. The typical gap is then 299 ms for the baseline and
  169 ms for optimized (1.77×), and the worst is 376 and 213 ms (also 1.77×).
- So part of the 1.98× headline depends on where the slow stretches fell. Saying this openly makes the report stronger.

![Gaps of one steady stream](figures/fig2-pressure-gaps.png)
*Figure 2. Steady stream s0 in the Pressure trace.*

### E. Failure: ordinary batching changed a token (recommended as the failure mode)
- We first tried normal padded batching. A batch of 8 took 43 ms, the same as a single request, so it was much faster.
- It changed **1 token in 1,376**. At that position the two best tokens (23 and 24) had exactly equal scores, so the
  rule picks 23. Batching shifted the rounding and it picked 24.
- Five of the 1,376 positions were exact ties, so this is a real risk. One wrong token costs a trace its latency marks.
- We gave up that speed for exactness, and lockstep is the result.

### Other limits worth a sentence
- **Python is still the bottleneck.** In an 8-request pass the GPU is busy for 132 of 185 ms.
- **Memory.** Pressure peaks 620 MiB above the baseline. The ablation uses nearly as much, so it comes from the saved
  prompt chunks and not from sharing the pass. By calculation, a saved 768-token prompt takes about 74 MiB.
- **Sessions differ.** The same baseline code gave 8,617 ms on 18 December and 9,902 ms on the 19th (Burst p95). Only
  compare variants measured in the same session.
- **Not measured:** how much prefix reuse contributes alone. The ablation keeps it on.

## 5. Contributions

Only you can write this. It must cover:
- who in the team did what;
- **reused code:** PyTorch, Hugging Face Transformers, the Qwen2.5 weights, the organizers' kit and setup scripts;
- **AI assistance:** Claude Code wrote the engine, benchmark code, tests, README, these notes and the charts, working
  from your direction. It also made the 18 December simulation forecast quoted in the hypothesis. Your team chose the priorities and ran the T4 sessions. Add anything else you used, and adjust
  this to what really happened.

---

## Practise for the live check

The judges will ask you to trace one scheduler or cache decision. Try answering these without looking:

1. *Why did step 5 of Pressure include two long-prompt chunks and not three?* Four tokens cost 4 and two chunks cost 4,
   which reaches the limit of 8.
2. *Why a limit at all?* Every stream in the pass waits for the whole pass. More chunks would mean longer gaps.
3. *Cache example:* Burst request b10 has the same 512-token prompt as b2. When b10 got a slot, its whole prompt and first
   token were already saved, so it was answered without any prompt computation. It even overtook b9, which is
   ahead of it in the queue (4,255 against 4,335 ms).
4. *Why can b9 reuse only 128 of its 256 tokens?* All 256 match the start of b1's 512-token prompt, but b1 was still
   mid-prompt at that point, so no first token was saved there. b9 must run its own last chunk to get one.
5. *What if two prompts differ in one token?* The lookup uses every token up to the boundary, so nothing from the
   differing chunk onwards is shared.
6. *Why not use the 0.5B draft model?* We didn't build or measure it. Checking several draft tokens at once would also change the
   matrix shapes, which is the rounding risk in E.

## Before you export the PDF

- [ ] 3–5 pages, in your own words
- [ ] All required measurements for all three variants, with a link to the raw JSON
- [ ] One win or regression tied to a counter or trace, and one failure or limit
- [ ] Contributions, including AI-assisted coding
- [ ] Saved as `report.pdf` at the top level of the repo
