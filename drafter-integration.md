# DS4.1 learned block drafter — TensorFold integration design

Status: DESIGN ONLY. No live engine, `~/tf-build`, or spark-a service was
touched. All engine claims are labelled VERIFIED (from the 135-patch
evidence in `drafter-research/dspark-internals.md`, read 2026-12-30) or
UNVERIFIED (no patch/code evidence). Python facts are VERIFIED by reading
`drafter.py` / `train.py` / `train-run-report.md` in this directory.

## 0. What replaces what

The learned drafter replaces the DSpark Markov proposer
(`markov_head.markov_w1/w2` chain) as the *proposal* source, keeping the
existing target-model verifier. It does **not** replace verification, the
taps capture, or slot management. DSpark Markov stays as the fallback when
the learned drafter is disabled, fails to load, or (Phase 2) underperforms
per-slot.

Why a learned drafter can plug in at the proposal seam: the current
system already drafts a whole block (default 7, range 1–15) per target
forward and verifies it exactly. The learned model emits exactly one
block of 16 non-causally, in one forward (VERIFIED `drafter.py:234-246`).

## 1. Trained model as actually trained (not the paper defaults)

| Property | As trained | Evidence |
|---|---|---|
| Layers / attention | 5, non-causal over the block | `drafter.py:166-179` (no mask, `repeat_interleave` GQA) |
| hidden / vocab / intermediate | 5120 / 129280 / 15360 | `DrafterConfig` `drafter.py:49-66` |
| heads | 32 Q × 160, 8 KV (GQA ×4) | `drafter.py:54-57` |
| block_size | 16 | `drafter.py:58` |
| num_taps | **3** (not 5) | `train-run-report.md`: `DrafterConfig(num_taps=3)`; `hidden.bin` = 3×5120 bf16/row |
| fc projection | `Linear(3×5120 → 5120)`, broadcast over block | `drafter.py:227, 240-241` |
| Conv | two-tap dynamic depthwise, group 16, before/after attn+MLP | `drafter.py:88-118` |
| Selector | rank 256, top_k 16, `S=U(b)+<A(a)⊙H(h_t), B(b)>` | `drafter.py:182-217` |
| Quantization | **none in trainer**; W4A16 is a design target, not trained | `drafter-trainer.md`: "No quantization … train dense, quantize later" |
| Checkpoint | `torch.save({"config": vars(cfg), "state_dict": ...})` | `train.py:178,180` |

Consequence: any design text saying 5 taps, W4A16-trained, or a shared
lm_head is wrong for this checkpoint. `lm_head` is separate and untied
(`drafter.py:231`).

## 2. Tap consumption — VERIFIED shape, UNVERIFIED semantics

VERIFIED: `w.taps` is bf16 `[n, 3 × hidden]`, handed over via
`iface.Target.VTable.taps` / `handTaps(slot)`; prefill calls it after
decoder replay, decode records `lastTaps(cs)` (dspark-internals.md §2).
The training dumps use exactly this layout: `hidden.bin` `[n, 3, 5120]`
bf16 LE, 30,720 B/row (train-run-report.md). So the engine already
produces the drafter's input format — no new tap capture is needed for
Phase 1.

UNVERIFIED (must be resolved before acceptance claims, not before wiring):
which three layer boundaries the streams are, and whether the "mean over
streams" at the boundary loses information the drafter needs
(dspark-internals.md §2, §4.1). The drafter was trained on these dumps,
so Phase 1 uses them as-is; if acceptance stalls, re-dumping un-averaged
per-layer taps is the fallback, which would require a new tap schedule
and `Taps{stride, map}` consumer updates.

Tap row → drafter: the drafter consumes the taps at the *last verified
position* (the block-start conditioning in `train.py:87`: `hidden[i]`
predicts `targets[i:i+16]`). The Zig side must feed `taps` reshaped
`[3, 5120]` (VERIFIED layout, C-order) into `fc`, i.e. flatten exactly
as `taps.reshape(B, -1)` in `drafter.py:240` — do not transpose or
re-order the three streams.

## 3. Weight loading: PyTorch checkpoint → safetensors

`export_drafter.py` (this directory) converts the checkpoint. It is
dependency-free except torch: it writes the safetensors format itself
(8-byte LE header length + JSON header + raw blobs), because the
`safetensors` Python package is not installed on this host (VERIFIED
2026-12-30). Smoke-tested on a randomly-initialized model: dense
round-trip of `fc.weight` verified bit-exact after bf16 cast, file size
and all 44 key shapes printed (`SMOKE_OK`); W4 export path runs.

Layout rules (the Zig loader's contract):
- Tensor names = PyTorch `state_dict` keys **verbatim**
  (`embed_tokens.weight`, `layers.0.attn.q_proj.weight`, …,
  `selector.predecessor_codebook.weight`). No aliasing needed — the
  `plan.zig` alias pattern used for `markov_head` (dspark-internals.md
  §5) is not required here.
- Dense mode: all 2-D weights + embeddings bf16; 1-D norm gains and
  biases fp32 (they are ≤5120 elements; see exporter).
- `--w4`: 2-D Linear weights with `in % 128 == 0`, excluding
  `embed_tokens`, `lm_head`, and both selector codebooks, are packed
  symmetric INT4 (group 128, scale = max/7, low nibble first) as
  `<key>.qdata` (U8) + `<key>.scale` (BF16) + manifest entry. Vocab-sized
  tables stay dense — they are ~1.3B params and dominate size; quantizing
  them is a separate decision, not in this exporter.
- `<out>.manifest.json` carries config, sha256, per-tensor
  dtype/shape, and the quantization table. The Zig loader must reject a
  manifest whose `num_taps`/`hidden_size`/`block_size` disagree with the
  compiled config (the exporter is the only place this check exists
  today).

UNVERIFIED: no engine safetensors loader was found in the patch set
(weights today are EXL3 shards; `plan.zig` specs are engine-internal).
Phase 1 therefore adds a dedicated drafter loader in
`zig/src/families/deepseek_v41/draft/drafter_load.zig` (NEW) rather than
reusing an EXL3 path. EXL3 conversion of the drafter is explicitly out
of scope: the drafter is a separate small model, not a target-model
shard, and EXL3's codebook format has no evidence of supporting the
selector codebooks / dynamic conv kernels.

## 4. Block drafting + verification reuse

### 4.1 Proposal (new)
One forward over the mask-token block (all 16 positions, non-causal),
conditioned on the 3 taps, yields `logits [16, 129280]` and
`hidden [16, 5120]` (VERIFIED `drafter.py:234-246`). The selector then
runs the parallel greedy walk of `draft_block` (`drafter.py:248-271`):
per position, score `top_k=16` candidates from that position's logits
against the previously chosen token via `pair_scores`
(`drafter.py:198-213`), pick argmax, continue. All pair scores are
parallel; only the 16-step predecessor chain is sequential.

Critical correction to `draft_block` for the engine: its pair scoring
duplicates the hidden context (`torch.cat([h_t, h_t])`, `drafter.py:265`)
— flagged in `drafter-trainer.md` as a TODO. The Zig implementation
must score the pair at positions `(t, t+1)` properly (predecessor hidden
at `t`, successor logit at `t+1`, per `pair_scores` docstring). The
Python `draft_block` is a smoke-test convenience, not the reference
for the engine walk.

### 4.2 Verification (reuse — do not rewrite)
VERIFIED in name/contract only: Exact Maximal Coupling (EMC,
patches 0027/0040), nucleus certification (0045), and the
100%-unbiased acceptance contract. The actual rejection-sampling loop
lives in upstream `lanes.zig`/`sampling` code absent from the patch
set (UNVERIFIED). The learned drafter must therefore expose, per
position, a **proposal distribution** `q_t` (softmax over the lm_head
logits, or the selector's top-16 renormalized — see §4.3), not just
greedy ids, or EMC acceptance breaks. Greedy-only output would break
the unbiasedness contract (dspark-internals.md §3.4).

Reuse map (VERIFIED files/functions from dspark-internals.md §4):
- `lanes.zig` / `depth.zig` / `costs.zig` — width-indexed D[S,W]
  pricing and the verify handoff; the drafter launcher feeds the same
  block/emit_j interface (`dspark_block` width + `emit_j`).
- `dspark_emit.zig` (`emitPassSlots*`, `blocks`) / `dspark_slots*.zig`
  (`portfolioFromEnv`, `chooseWidthSlots`) — replaced/extended by
  `drafter.zig` (`draftBlock`) for the learned path; Markov `draftChain`
  / `launchFull` / `launchWidth` in `sampling.cu`/`glue.cu` stay as the
  fallback.
- `aot_needs.zig` / `DRAFT_GRAPHS_MAX` — graph capture must enumerate
  the new launcher's shapes (block 16, single forward).
- `platform/environment_dsv41_rules.zig` + `scripts/config.sh` +
  `start.sh` — config plumbing (see §5).

### 4.3 Proposal distribution decision (OPEN, blocks kernel K3)
`pair_scores` is a ranking score, not a probability. Two options, both
unproven: (a) verify against `q_t = softmax(logits_t / T)` and use the
selector only to *order* the top-16 candidates for emission; (b) define
`q_t` over the top-16 by softmax of `S_t(·, b)` with a temperature,
renormalized. Option (a) keeps EMC exactly as today and only changes
which token is proposed first; option (b) changes the acceptance math
and needs a new unbiasedness proof. **Recommendation: (a) for Phase 1.**

## 5. Config knobs (new, following the `DSPARK_*`/`DRAFT_*` pattern)

All in `platform/environment_dsv41_rules.zig` (VERIFIED pattern),
mirrored in `scripts/config.sh` (`TF_DSV41_*` export block) and gated
in `start.sh` like `--no-drafts`. `DRAFTS=0` remains the kill-switch.

| Knob | Default | Meaning |
|---|---|---|
| `TF_DSV41_DRAFTER_ENABLE` | 0 | 1 = learned drafter; 0 = DSpark Markov (current) |
| `TF_DSV41_DRAFTER_PATH` | (none) | path to `drafter.safetensors` + `.manifest.json` |
| `TF_DSV41_DRAFTER_BLOCK` | 16 | must equal manifest `block_size`; mismatch = refuse load |
| `TF_DSV41_DRAFTER_TOP_K` | 16 | selector top-k (manifest `selector_top_k`) |
| `TF_DSV41_DRAFTER_QUANT` | dense | `dense` or `w4` — must match the manifest, not just the file |
| `TF_DSV41_DRAFTER_FALLBACK` | 1 | 1 = fall back to Markov on load failure; 0 = fail startup |

## 6. Integration points (file:line, with evidence labels)

The engine has no compilable checkout on spark-a (VERIFIED:
`~/tf-test/zig/` holds only patches 0001–0135 — dspark-internals.md
header). Lines below are therefore patch-set locations, not a tree to
edit blindly; re-verify against `~/tf-build` (baseline d854f191 +
`dump-hook.patch`) before editing.

| # | Location | Change | Evidence |
|---|---|---|---|
| 1 | `zig/src/families/deepseek_v41/draft/drafter_load.zig` (NEW) | safetensors + manifest loader, config cross-check | UNVERIFIED (no loader exists) |
| 2 | `zig/src/families/deepseek_v41/draft/drafter.zig` (NEW; skeleton shipped) | 5-layer non-causal forward, dynamic conv, RoPE, GQA, selector walk | UNVERIFIED (kernels not written) |
| 3 | `zig/src/families/deepseek_v41/dspark_emit.zig` — `emitPassSlots*`, `blocks` | dispatch to drafter when `DRAFTER_ENABLE=1` | VERIFIED (patch evidence) |
| 4 | `zig/src/families/deepseek_v41/dspark_slots*.zig` — `portfolioFromEnv`, `chooseWidthSlots` | width portfolio for block 16 / `emit_j` | VERIFIED (patch evidence) |
| 5 | `zig/src/families/deepseek_v41/lanes.zig` / `depth.zig` / `costs.zig` | verify handoff: proposal `q_t` from drafter logits | UNVERIFIED (loop is upstream, absent) |
| 6 | `platform/environment_dsv41_rules.zig`, `scripts/config.sh`, `start.sh` | §5 knobs | VERIFIED (pattern) |
| 7 | `zig/src/families/deepseek_v41/plan.zig` | drafter tensor specs + calib-cache identity (new drafter changes calibration) | VERIFIED (patch 0002/0006 pattern) |
| 8 | `aot_needs.zig` / `DRAFT_GRAPHS_MAX` | enumerate drafter launcher shapes | VERIFIED (patch 0052) |
| 9 | tap capture (`block.zig` `Options.taps`, `iface.Target.VTable.taps`, `handTaps`) | **no change Phase 1** — `w.taps` already matches training layout | VERIFIED (§2) |

## 7. Acceptance / throughput gates

From `eval-harness.md` (VERIFIED as the fleet's own gate): a win
requires **both** at the same width and workload, full runs only
(≥3 reps, median, ≥1000 drafted tokens, warm-up excluded):

- Acceptance ≥ 73% at width 5/8, counters
  `tensorfold:mtp_drafted_total` / `tensorfold:mtp_accepted_total`
  (delta before→after).
- Throughput x1 ≥ 53.7, x4 ≥ 113.3, x8 ≥ 140.3 tok/s
  (`eval_drafter.py --mode all`).
- Re-measure the DSpark baseline with the same harness first if the
  published numbers came from a different workload (harness rule).
- Width honesty: the drafter emits 16, DSpark's baseline is width 5/8.
  Acceptance at width 16 is not comparable to 73% at 5/8; gate on
  tokens-per-forward and throughput at the drafter's own width, and
  report the DSpark width-16 number (re-measured) as the same-width
  comparator. Do not claim a win from a narrower drafter width.

## 8. Remaining kernel work (explicit)

- **K1** Zig forward: embed + `fc` tap conditioning, 5 non-causal
  attention layers (GQA repeat, per-head RMSNorm, RoPE θ=500000),
  SiLU-gated MLP — bf16 GEMV/GEMM over T=16.
- **K2** Dynamic depthwise conv: content-dependent kernel
  (`base_kernel` + `correction` linear), group 16, two taps, before
  and after each attn/MLP sublayer.
- **K3** Selector walk with a proper `(t, t+1)` pair scoring and the
  §4.3 proposal-distribution decision (option (a) recommended).
- **K4** W4 dequant GEMM (INT4 group-128 symmetric) — only if
  `DRAFTER_QUANT=w4`; dense bf16 path is the Phase 1 default.
- **K5** Graph capture / `aot_needs` enumeration for the new launcher.
- **K6** Tap-boundary identification (which three layers) — needed
  only if re-dumping un-averaged taps; not needed for Phase 1.
- **K7** Full-run evaluation on spark-b/a against §7 gates; the
  checkpoint at the time of writing is still training
  (`train-run-report.md`: step 250+, ~15 h epoch), so no trained
  acceptance number exists yet.

## 9. Risks

- The drafter is trained on dump targets whose post-sampling
  semantics are UNVERIFIED (`dump-hook.md` caveat, carried in
  `train-run-report.md`) — acceptance may be capped by label noise.
- `pair_scores` ranking ≠ calibrated `q_t`; §4.3 option (a) mitigates
  but the selector's value over plain top-k logits is unmeasured.
- 129280×5120 `lm_head` bf16 ≈ 1.3 GB and `embed_tokens` ≈ 1.3 GB —
  the drafter is ~2.6 GB before layers; memory budget vs. the EXL3
  target model is UNVERIFIED on the sparks.
