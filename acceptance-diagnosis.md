# Acceptance diagnosis: learned drafter 74.4% vs DSpark Markov 73.2% (live, spark-a :8888)

Date: 2026-12-31. Read-only investigation. Live service not touched. All numbers
reproduced this session on spark-b (192.168.5.23) unless marked otherwise.
Offline eval: `~/offline_eval.py` on spark-b (written for this diagnosis;
`eval_drafter.py` is live-metrics only — it snapshots `/metrics` before/after
HTTP calls, `eval_drafter.py:43-103` — so it cannot give per-position numbers).

## Headline

The 1.3-pt gap is **not** explained by a tail collapse, a dead selector, or
underfitting the first epoch. The measured picture is: (1) the model is in a
hard CE plateau (~5.5) since step ~14k of 23,357; (2) per-position top-1
accuracy is **flat** across positions (11.3% at pos 0 → 8.6% at pos 15) —
the block is uniformly weak, not tail-collapsed; (3) the architecture
conditions every position on a single start-of-block hidden vector and
all-mask inputs, so no position gets autoregressive context. **INFERRED:**
the live acceptance number (74.4%) cannot be top-1 accuracy (offline top-1
is 9.0%); acceptance must be driven by the selector/top-k walk and target
sampling, so top-1 profiles are a proxy, not the metric. The highest-leverage
fix is therefore architectural (feed predicted tokens / autoregressive
refinement), not more epochs.

## 1) Loss trajectory — VERIFIED

Parsed all 467 log lines of `~/drafter-ckpt/train-epoch1-v2.log` (spark-b):

| Decile (steps) | Loss mean | CE mean | Selector mean |
|---|---|---|---|
| 50–2,300 | 6.80 | 6.72 | 0.080 |
| 2,350–4,650 | 6.25 | 6.20 | 0.045 |
| 4,700–7,000 | 6.23 | 6.19 | 0.041 |
| 7,050–9,300 | 6.05 | 6.01 | 0.039 |
| 9,350–11,650 | 6.15 | 6.11 | 0.042 |
| 11,700–14,000 | 5.88 | 5.85 | 0.033 |
| 14,050–16,350 | 5.51 | 5.48 | 0.031 |
| 16,350–18,650 | 5.51 | 5.48 | 0.029 |
| 18,700–21,000 | 5.50 | 5.47 | 0.028 |
| 21,050–23,350 | 5.64 | 5.59 | 0.043 |

- Final-decile loss is **not falling**: last 10k steps mean 5.56 vs decile 8
  5.50; the final 1,000 steps (5.77) are *worse* than the 14k–21k plateau.
  The last 7 logged steps include CE 8.74 / 9.47 (steps 23,250–23,350).
- vs random: ln(129,280) = **11.77** (VERIFIED, computed). Final CE 5.59 is
  6.18 nats below random, but the curve flattens ~9k steps before the end —
  extra steps at the same recipe would not have moved it materially.
- vs copy-previous baseline: copy-prev rate in the dump is only **4.38%**
  (VERIFIED, 2,045,779 adjacent pairs across all shards, `offline_eval.py`
  Markov pass), so a repeat-token baseline is weak; no CE number for it was
  measured (UNVERIFIED).
- Per-position CE: `drafter_loss` (`drafter.py:299`) is a plain
  `F.cross_entropy` over **all 16 positions, uniform weight, no mask** —
  no position weighting and no pos-0 vs deeper split is logged. The only
  per-position CE measured is the offline eval in §2: 7.56 (pos 0) → 8.13
  (pos 15), i.e. a shallow 0.57-nat gradient, not a collapse.
- Note: offline eval mean CE on shard-000133 is **7.86**, higher than the
  training-log decile mean (5.5). A single-window cross-check through the
  trainer's own `Shard`/`drafter_loss` gave CE 6.51, so the eval harness
  agrees with the trainer on a window; the residual gap is UNVERIFIED
  (candidate: stride-4 sampling vs stride-1 batches, OOV-window skipping).
  Treat absolute CE levels as approximate; relative pos-0 vs pos-15 and
  pilot vs final comparisons are internally consistent.

## 2) Position profile — VERIFIED (offline, shard-000133, 1,429 windows, stride 4)

Top-1 accuracy / CE by block position, `ds41-drafter-epoch1.pt` (offline_eval.py):

| pos | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acc | .113 | .155 | .090 | .125 | .097 | .086 | .078 | .117 | .068 | .076 | .057 | .090 | .066 | .073 | .058 | .086 |
| CE | 7.56 | 7.23 | 7.55 | 7.36 | 7.89 | 7.81 | 7.92 | 7.75 | 8.10 | 7.94 | 8.11 | 7.95 | 8.14 | 8.09 | 8.27 | 8.13 |

- **No tail collapse.** Pos 0 (11.3%) and pos 15 (8.6%) differ by 2.7 pts;
  the profile is noisy-flat. The hypothesis "mean dragged by positions
  8–15" is CONTRADICTED by this measurement.
- Mean top-1 acc 9.0%, mean CE 7.86. Top-16 recall (the selector's candidate
  ceiling, since `draft_block` picks only from top-16 logits,
  `drafter.py:259`): 37.8% mean, 44.4% pos 0, 30.2% pos 15.
- Caveat (INFERRED): live acceptance 74.4% ≫ offline top-1 9.0%, so live
  acceptance is not top-1 accuracy (selector walk + target-side sampling
  verification). This eval measures the CE-trained head, not the deployed
  acceptance path. `draft_block` itself could not be run on CUDA because it
  hard-codes CPU tensors (`drafter.py:257-258`) — a real bug for GPU use
  (VERIFIED, RuntimeError reproduced), so the selector walk was measured
  only via its top-16 ceiling.

## 3) Selector — VERIFIED (partially) / UNVERIFIED (degeneracy)

- Training selector loss fell 0.46 → ~0.03 (last-half mean 0.0325; decile
  means 0.080 → 0.028) — it is **not** stuck at ~0 and was trained.
  But the task is trivial: `selector_ranking_loss` (`drafter.py:274-292`)
  scores the gold successor against a **uniform random vocab id**, and the
  pair score includes the raw logit term `U_t(b)` (`drafter.py:212`), which
  alone beats a random negative. A ~0.03 loss therefore does NOT prove the
  codebook term `<A(a)·H(h), B(b)>` does anything (INFERRED).
- Exported codebook stats (epoch1.pt, measured): predecessor/successor
  codebook std **0.0178** vs init 0.02 (`drafter.py:191-192`) — the
  codebooks barely moved from init, while `hidden_projection` norm is
  13.7. That is consistent with the dot term being under-trained / the
  logit term carrying the loss (INFERRED). No "block all-223" degeneracy
  was reproduced — that parity note was on a small-config smoke test
  (`drafter-kernel-report.md:33`), not the trained checkpoint
  (UNVERIFIED for the trained checkpoint; a live `draft_block` run on GPU
  is blocked by the CPU-tensor bug above).
- Verdict: selector is used in `draft_block` (`drafter.py:248-271`) but its
  discriminative contribution is unproven; it cannot rescue a head whose
  top-16 recall is only 37.8%.

## 4) Data limits — VERIFIED

- **OOV filtering:** `FILTERED_OOV_BLOCKS total=15977` (log header,
  `train.py:166`; counted during the `total_steps` pre-pass at
  `train.py:165`). 15,977 / 749,062 stride-1 windows = **2.1%** — not a
  data killer. (First run crashed on these: `train-epoch1.log` shows the
  CUDA assert on target 0xFFFFFFFF; v2 fixed it via the filter,
  `train.py:97-100`.)
- **Stride-1 redundancy:** 749,062 windows from **40,182 runs** (counted
  with the trainer's exact run-building rule, `train.py:72-88`):
  **~18.6 windows per run**, each interior position seen ~16× per epoch.
  Effective unique information is the 40k runs, not 749k examples.
  One epoch = 23,357 steps × batch 32.
- **Effort mix:** UNVERIFIED from the data itself — `index.jsonl` rows
  carry no effort field (measured: keys are shard/row/n/taps/hidden/dtype/
  target_token/position/request_id/step_kind only). `full-collect-report.md:24-36`
  reports ≥500 requests per effort with low/medium exceeding it, but the
  exact distribution was not re-derived here.
- **Prompt filter:** no `raw>34` filter exists in the current
  `gen_corpus.py` (grep: no such line); prompts are the `EFFORTS` loop
  with `reasoning_effort` payload (`gen_corpus.py:215-218,260-261`).
  Short-prompt bias is UNVERIFIED.
- **Pilot vs final (the key test):** pilot100.pt on the same shard:
  mean CE **9.58**, top-1 **4.0%** vs final CE 7.86 / acc 9.0%. Final ≫
  pilot, so 1 epoch at lr 1e-4 *did* help — but §1 shows it plateaued by
  step ~14k. More of the same epoch would not help; a second epoch on
  the same stride-1 windows would mostly re-memorise overlaps (INFERRED).

## 5) Baseline ceiling — VERIFIED (with a caveat)

- Markov bigram (prev token → next, MAP, all 134 shards, 2,045,779
  adjacent pairs): top-1 **32.9%**; copy-prev 4.38%.
- This is **higher** than the learned drafter's offline top-1 (9.0%) — a
  CONTRADICTION with the live result (74.4% vs 73.2%) unless live
  acceptance ≠ top-1 MAP accuracy. The Markov number here uses the
  *previous gold token* as context (cheating vs. draft-time, where the
  previous token is itself a draft), so it overstates the Markov drafter's
  deployable ceiling (INFERRED). The honest statement: no per-position
  Markov acceptance ceiling could be measured from the dump alone, because
  the dump stores only verified tokens, not the DSpark Markov tables /
  draft-time contexts (UNVERIFIED). The headroom question cannot be
  answered from offline data as collected — that itself is a finding.

## Ranked causes

1. **Structural conditioning ceiling (INFERRED, strongly supported by code).**
   Every position is predicted from one start-of-block hidden vector
   broadcast via `fc` (`drafter.py:227,240-241`) with all-mask inputs
   (`train.py:179,181`; `drafter.py:257`). No previous-token context ever
   enters the model. This explains the flat-but-low profile (§2): the
   model is a one-shot 16-way forecast, not a sequential drafter.
2. **CE plateau / capacity-vs-data, not epochs (VERIFIED).** Loss flat at
   ~5.5 for the final ~9k steps (§1); pilot→final improved, so the model
   can learn, but the recipe saturates. Stride-1 overlap (§4) inflates
   step count without new information.
3. **Selector contributes nothing measurable (INFERRED).** Trivial
   random-negative loss (§3); codebooks ~init std. The "all-223" parity
   flag was a smoke-test artefact, not reproduced on the trained ckpt.
4. **Baseline ceiling unknown (UNVERIFIED).** Live Markov acceptance
   73.2% vs offline Markov MAP 32.9% shows the two metrics differ; the
   dump does not record Markov tables, so the theoretical headroom for a
   learned drafter cannot be quantified from current artifacts.

## Highest-leverage fix

**Give the drafter autoregressive context** — feed the previous *drafted*
token as input (teacher-forcing on gold during training, `draft_block`
walk feeding its own predictions at inference) instead of all-mask
inputs. This attacks cause 1, which bounds every position equally.
Second: per-position loss weighting (up-weight pos 0–3, which acceptance
actually rewards first) and a hard-negative selector loss (negatives from
the top-16, not uniform random). Third: collect DSpark Markov tables in
the dump so the ceiling question (§5) becomes measurable. More epochs of
the current recipe: lowest priority (plateau, §1).
