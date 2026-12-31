# Drafter v2 — code changes only (no retrain, no deploy)

## Files changed
- `drafter-build/drafter.py`: `DrafterModel.prev_token_proj` (zero-init, ~line 235); `forward(..., prev_ids)` (j>0 prev-token conditioning, j=0 zeroed); `draft_block` device-aware + self-feeding one-forward-per-position walk; `pair_scores` K-axis broadcast for hard negatives; `selector_ranking_loss` hard negatives = top-16 candidates excluding gold (weight unchanged, default 1.0 in `drafter_loss`); `drafter_loss` teacher-forced `prev_ids`.
- `drafter-build/export_drafter.py`: `export()` inserts zero-init `prev_token_proj.weight` when absent (pre-v2 checkpoints).
- `drafter-build/dump-hook.patch`: `dumpMarkovTables` (once per process, on first `deviceWrite` state init) dumping `dspark.markov.w1/.w2` bf16 to `<dir>/markov-tables/*.bin` + `markov-tables.json`, gated by existing `TF_DSV41_DRAFT_DUMP`/`TF_DSV41_DRAFT_DUMP_DIR`; `if (n >= 66) return;` isolation in `deviceWrite`. Fixed hunk header `+1,250` -> `+1,291` (stale count truncated the applied file at 250 lines on first try).
- Synced: spark-b `~/drafter-train/{drafter.py,export_drafter.py}`; spark-a `~/tf-test/zig/patches-upstream/dump-hook.patch`. spark-b `~/drafter-train/train.py` was a pre-existing evolved version (real-dump `Shard`, no MANIFEST) and was NOT overwritten; v2 needs no train.py change (`drafter_loss` builds prev_ids internally).

## Verification
- `drafter.py` CPU smoke: `SMOKE_OK`, selector=1.405.
- 20-step synthetic CUDA on spark-b: `SYNTHETIC_TRAIN_OK`, loss finite (6.8-7.4); selector >0 (~1.2-1.5). Selector does not decrease on random synthetic targets (unlearnable by construction) — real-data check below.
- 20-step real-data CUDA (shard-000000, spark-b `train.Shard`): `REAL20_OK`, loss finite throughout (3.98-22.87, first steps wild at lr 1e-4 from random init); selector >0 every step (0.37-9.24).
- Export: `--smoke` exit 0 (prev_token_proj.weight [64,64] listed); `--ckpt ~/drafter-ckpt/pilot100.pt` exit 0, printed `prev_token_proj.weight absent ... inserted zero-init default`, exported 96 tensors.
- `git apply --check` on spark-a clean tree (83b5b7f + upstream `[0-9]*.patch`): CHECK=0, APPLY=0, 291 lines, `zig fmt --check` parses (exit 1 = formatting diff only, no syntax error).
- No Zig source files changed (only the patch text), so no dsv41-serve build was run.

## Known limitations
- >=66 crash root cause UNVERIFIED; isolated by skipping the dump readback for `n >= 66` (threshold matches full-collect-report: 65 OK, 67 crash). Decode ingests with n<66 are unaffected.
- Markov dump uses `r.weights.get("dspark.markov.w1"/".w2")` with `.ptr`/`.len` (bytes); compile-checked only via `zig fmt` parse, not a full build. Weights are TP-sharded as loaded on each rank (same as engine use).
- `draft_block` now runs block_size forwards; slower than v1's single forward, exact conditioning.
