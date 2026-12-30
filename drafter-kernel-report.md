# Drafter kernel report (K1–K7)

Date: 2026-12-30. Host: spark-a (~/tf-build, baseline d854f191 + dump-hook.patch,
committed locally as `edb8e4b0 baseline: dump-hook tap dump`). No running
TensorFold service/container was touched. No subagents spawned.

## Status by work item

Mapping note: the design §8 numbering (K1 forward, K2 conv, K3 selector,
K4 W4, K5 graph capture, K6 tap boundaries, K7 evaluation) and the task's
K1–K7 (K1 load, K2 taps, K3 forward, K4 selector, K5 block/q_t, K6 knobs,
K7 wiring) differ. This report uses the **task's** K1–K7.

- **K1 — weight loading: IMPLEMENTED (CPU).**
  `zig/src/families/deepseek_v41/drafter.zig:98` `load()`: safetensors
  header parse (8-byte LE length + JSON), tensor map, `<stem>.manifest.json`
  discovery, manifest cross-check of `num_taps`/`hidden_size`/`block_size`/
  `num_hidden_layers`/`vocab_size` (error.ManifestMismatch), dense bf16 /
  fp32 1-D / U8 `.qdata`+`.scale` handling, quant-mode rejection
  (error.BadQuantMode). Tested: dense load, manifest-mismatch, w4 parse.
- **K2 — tap consumption: IMPLEMENTED (CPU).**
  `drafter.zig:389` `draftBlock`: bf16 taps `[num_taps × hidden]` converted
  to f32 in C-order (no transpose/re-order), flattened into `fc.weight`
  (incl. bias), broadcast over the block. Tested via golden taps.
- **K3 — 5-layer non-causal forward: IMPLEMENTED (CPU f32 reference only).**
  Same file: embed(mask)+cond, per layer input/post-attention RMSNorm,
  two-tap dynamic depthwise conv (group 16, per-position correction),
  GQA attention (32×160 Q, 8 KV, per-head RMSNorm, RoPE θ=500000,
  non-causal softmax), SiLU-gated MLP, final hidden/norm + lm_head.
  **The CUDA/GPU forward is NOT implemented** — `draftBlockGpu`
  (`drafter.zig:384`) returns `error.Unimplemented`, marked in source and
  tested. CPU forward is a correctness reference, not a throughput path.
  Parity: Python `drafter.py` (seed 42, small config) vs Zig on identical
  bf16 taps — drafted block `[136×8]` matches; q_t rows sum to 1.
- **K4 — candidate selector: IMPLEMENTED (CPU).**
  `draftBlock` selector walk: per-position top-k from logits, pair score
  `logits[t, cand] + <gate(h_pre) ⊙ pred_codebook(prev), succ_codebook(cand)>`
  with predecessor hidden at `t-1` (fallback `t` at t=0) — no duplicated
  hidden context (the Python `draft_block` hack is not reproduced).
- **K5 — block drafting + q_t exposure: IMPLEMENTED (CPU).**
  `DraftOutput{ block: []u32, q: []f32 }` — full softmax over lm_head
  logits per position (design §4.3 option (a)), exposed for Maximal
  Coupling verification. Block = selector walk over the block.
- **K6 — config knobs: IMPLEMENTED (registry only).**
  `zig/src/platform/environment_dsv41_rules.zig` (after line 134):
  `TF_DSV41_DRAFTER_ENABLE` (flag), `_PATH` (path), `_BLOCK` (u32 1..32),
  `_TOP_K` (u32 1..64), `_QUANT` (word: dense|w4), `_FALLBACK` (flag).
  Not yet mirrored in `scripts/config.sh` / `start.sh` (no such scripts
  found in this checkout — the engine is driven by env directly).
- **K7 — wiring into dspark_emit / dspark_slots_ingest: PARTIAL (guard only).**
  `zig/src/families/deepseek_v41/dspark_emit.zig:679`
  `drafterEnabledFromEnv()` / `drafterFallbackFromEnv()` — explicit seam
  making the ENABLE/FALLBACK decision at the emit site. **No runtime
  dispatch** exists: `emitPassSlots*` still emits Markov passes only,
  because there is no CUDA drafter launcher to dispatch to. Fallback
  semantics are documented in the guard, not enforced in a call path.

## Build & test evidence (VERIFIED on spark-a)

- `~/zig017/zig test zig/src/families/deepseek_v41/drafter_test.zig`
  (run from that directory): **All 4 tests passed** — dense load +
  draftBlock parity, manifest mismatch rejected, w4 load parses,
  GPU stub unimplemented.
- `zig test drafter_smoke_test.zig`: 1/1 passed.
- `~/zig017/zig build dsv41-serve -Dnvcc=/usr/local/cuda/bin/nvcc
  -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc
  -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin -Dsm=121
  -Doptimize=ReleaseFast -j2`: **BUILD_EXIT=0**.
- Patch: baseline committed (`edb8e4b0`), then
  `git add -N` new files + `git diff --binary HEAD > ~/drafter-kernel.patch`
  (599,650 bytes, 11 files). `git apply --check` in a clean temporary
  worktree at HEAD: **APPLY_CHECK=0**, applied cleanly. (The prescribed
  `git stash -u` verification could not run: `git stash -u` refuses
  intent-to-add entries, so the tree never stashed; the clean-worktree
  check is the equivalent proof.)

## Remaining work (exact)

1. **CUDA drafter kernel** (the main gap): bf16 GEMM/GEMV launcher for the
   5-layer forward + dynamic conv + lm_head on GPU, wired into
   `dspark_emit`/`dspark_slots_ingest` dispatch and `aot_needs`
   graph enumeration (design K5/graph capture). Until then K7 cannot
   emit learned drafts in the running engine; the CPU `draftBlock`
   is a reference only.
2. `scripts/config.sh` / `start.sh` mirroring of the K6 knobs if/when
   those scripts exist in the deployment tree.
3. Real-checkpoint parity: rerun the golden test against a trained
   checkpoint (current golden is a random-init small model).
4. Acceptance evaluation per design §7 (acceptance ≥73% at width 5/8,
   throughput gates) — requires (1) and a trained checkpoint.
5. W4 forward path on GPU (CPU dequant exists in `linear()`).
