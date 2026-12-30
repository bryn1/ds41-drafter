# DSpark tap dump hook — TF_DSV41_DRAFT_DUMP

Companion patch: [dump-hook.patch](dump-hook.patch). **Re-grounded 2026-12-29
against the real upstream tree on spark-a** (`~/tf-build`, HEAD
`83b5b7f186570f74066f31454b43f499d54a8628`, all 134 `patches-upstream/*.patch`
applied in filename order, `applied_ok=134 fail=0`, VERIFIED this session).
The device→host readback blocking item is now resolved with a real API —
see "D2H readback (VERIFIED)" below. Remaining anchors that the tree cannot
prove are labelled UNVERIFIED in the patch and in the table at the end.

> **Fix 2026-12-29 (dump-hook.patch off-by-one):** the `draft_dump.zig` new-file
> hunk was declared `@@ -0,0 +1,168 @@` but contained only 167 real file lines;
> the extra count pulled the next file's header into the new file as its line 168
> (`diff --git … dspark_emit.zig`). `git apply` accepted it; compilation caught
> it. Fixed: header corrected to `@@ -0,0 +1,167 @@` and the stray
> `+diff --git … dspark_emit.zig` line removed. Re-verified on spark-a from a
> clean reset to `83b5b7f` + 134 upstream patches: `git apply --check` exit 0,
> `draft_dump.zig` is 167 lines ending in clean Zig (`}`), and
> `grep -rn "diff --git" --include="*.zig" .` returns 0 hits.

## What is captured

| Item | Value |
|---|---|
| Source buffer | The `x` input to `Ds.mainProj` in `zig/src/families/deepseek_v41/dspark_emit.zig` — the DSpark tap concatenation, shape `[n, K]`, `K = len(cfg().dspark_targets) * D` (0018 hunk, line 28). The 0054 `block.zig` comment defines the underlying taps as `"w.taps"` bf16 `[n, 3 x hidden]`. |
| Tap layer set | `cfg().dspark_targets` — the DSpark set, unchanged. The exact layer indices are **UNVERIFIED** (no writer hunk exists in the patch set; prior research §2). This hook does not widen the set. `hidden` (= `D`) is **UNVERIFIED** from the patches; `sampling-plan.md` cites `hidden_size 5120`, `num_hidden_layers 40` from `config.json` (not in the patch set). |
| Rows | Every row `n` of the main-proj input that DSpark consumes (not only the last row — the emit site sees the full block). Per-row metadata (position / request id / step kind) is recorded when the emit site can supply it; otherwise sentinel values (`position: -1`, `request_id: null`, `step_kind: "unknown"`). **UNVERIFIED** whether `d.st.tokens()` yields the target tokens at this site (see below). |
| Target token | Second glue argument: `d.i32s(d.st.tokens(), &.{e.n}, &.{1})`. **UNVERIFIED** — `d.st.tokens()` is evidenced in the attention hunk as the token window `[n, W]`, not as the just-sampled target token; the acceptance/verification loop that produces the ground-truth token is upstream-only. If this arg is not the target token, `index.jsonl`/`targets.u32` are wrong for training — fix the source of this argument before trusting dumps. Unknown tokens are written as `0xFFFFFFFF`. |
| Dtype | bf16 passthrough, little-endian, exactly as read from the device buffer (no FP32 upcast). **UNVERIFIED** that `x` is bf16 at the main-proj site (the 0018 hunk converts `L.moe`/`L.part` to bf16 under `e.o.r1`, but does not state `x`'s dtype). |
| Request id | `RowMeta.request_id` in `index.jsonl`. **UNVERIFIED** source at the emit/glue site — no request-id accessor is evidenced in the patch set. The field is present in the schema so a training loader can key on it once a real source is wired. |

## Env gate (off by default, zero cost when off)

- `TF_DSV41_DRAFT_DUMP` — bool, default `false`. `TF_DSV41_DRAFT_DUMP_DIR` —
  shard root; dumping requires **both** (a set dir with the flag off, or the
  flag on with no dir, dumps nothing).
- Read once at startup in `serve_knobs_apply.zig::apply` into
  `block.Options.draft_dump` / `draft_dump_dir` (following the 0054
  `ds_expert_topp` pattern), and registered in
  `zig/src/platform/environment_dsv41_rules.zig`.
- When off, `mainProj` emits no `draft_dump` glue op, so the generated graph
  is byte-identical to the unpatched engine. The two `glueFn` handlers are
  only reachable if the op was emitted.
- **Fixed (Zig 0.17, 2026-12-29):** `std.process.getEnvVar` does not exist
  in Zig 0.17. `serve_knobs_apply.zig` now reads the dir via the tree's
  `env()` accessor (`serve_knobs.zig`, a `Get` returning `?[]const u8`), and
  `draft_dump.zig` via `@import("sys").environment.rawText(...)`. Also
  fixed: `@intCast` → `@as(usize, ...)` for `row_bytes`, and
  `environment.Kind` `.bool` → `.flag` / `.string` → `.path` (neither
  `.bool` nor `.string` is a member of the enum). Regenerated
  `dump-hook.patch` against the committed 134-patch baseline (upstream
  `83b5b7f` + `patches-upstream` 0001–0134); `git apply --check` on the
  reset baseline: `CHECK_EXIT=0`.
- No calib-cache identity bump is included: the flag changes no numerics, so
  `serve_engine.zig`'s `calibConfigId` key list is intentionally untouched.
  (If a reviewer prefers hashing the flag into the identity anyway, add both
  names there — marked as a judgement call, not required.)

## On-disk format (sharded .bin + .jsonl index)

```
<TF_DSV41_DRAFT_DUMP_DIR>/
  shard-000000/
    hidden.bin    bf16 LE, row-major [n_rows, taps*hidden]
    targets.u32   u32 LE, one target token per row (0xFFFFFFFF = unknown)
    index.jsonl   one JSON object per row:
                  {"shard":0,"row":0,"n":1,"taps":3,"hidden":5120,
                   "dtype":"bf16","target_token":12345,"position":-1,
                   "request_id":null,"step_kind":"unknown"}
    MANIFEST.json written on shard rotation / deinit (dtype, taps, hidden,
                  rows, byte counts). [UNVERIFIED: not yet emitted by the
                  writer in this patch — see "Remaining work".]
  shard-000001/ ...
```

- Shard rotation at 512 MiB of `hidden.bin` (`default_max_shard_bytes` in
  `draft_dump.zig`). At 3 taps × 5120 hidden × 2 B ≈ 30.7 KB/row, one shard
  holds ≈ 17k rows.
- All writes go through `draft_dump.Writer.appendRow`, which validates row
  length (`taps*hidden*2` bytes) before appending.
- **D2H readback (VERIFIED, 2026-12-29):** `draft_dump.deviceWrite` syncs the
  runner stream and copies with `cuda.DeviceBuffer.download` — the same
  pattern as `dspark_gpu_device.zig` `hostStep` (stream.synchronize, then
  `cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = try r.tensorAddr(t), .len = … }, 0, …)`).
  The underlying API is `cuda/memory.zig:123` `download(d, src, out)`
  ("Reads an unowned device span using the same integrated-device staging
  as DeviceBuffer.download"), backed by `DeviceBuffer.download` at
  `cuda/memory.zig:205`. `run.Runner` carries both ingredients:
  `d: *const cuda.Driver` and `stream: cuda.Stream` (`run.zig:45-47`), and
  `tensorAddr` at `run.zig:183`. The token tensor is downloaded the same
  way (n×4 bytes, i32 LE). This is a per-step synchronous copy, so it costs
  a stream sync per `mainProj` call while the gate is on — acceptable for a
  dedicated sampling run, not for a served lane.

## How to apply

After the upstream patch set, in this order (the anchors are taken from the
post-0018 / post-0054 images):

```bash
# inside ~/tf-build at 83b5b7f, after ALL patches-upstream in filename order
# (0001..0134; VERIFIED applied_ok=134 fail=0 on 2026-12-29):
git apply --check drafter-build/drafter-build/dump-hook.patch   # VERIFIED: CHECK_EXIT=0
git apply drafter-build/drafter-build/dump-hook.patch            # VERIFIED: real apply succeeds
```

The patch targets the fully-patched tree, not the pre-0018 image: its
hunk headers/context were corrected against the real files on 2026-12-29
(all hunks off-by-one in the original; the `dspark_emit` hunk's indent was
wrong by one space). Verify after applying: `zig build` (no `zig` binary
is installed on spark-a, so compile-check is still UNVERIFIED), then run
with the flag unset and confirm no `draft_dump` op appears in the emitted
graph.

## Remaining work (blocking / follow-up)

1. ~~Implement the D2H readback~~ — DONE 2026-12-29: `deviceWrite` now syncs
   `r.stream` and uses `cuda.DeviceBuffer.download` (VERIFIED above).
   Compile-verification still pending: no `zig` binary on spark-a, so only
   `git apply --check` was run (see "How to apply").
2. **Confirm the target-token source** at the main-proj site; if
   `d.st.tokens()` is not the post-verification target token, move the
   capture to the acceptance loop (upstream-only, `lanes.zig`).
3. **Confirm `x` dtype/layout** at main-proj and whether to capture
   pre-main-proj taps or the 3×hidden `w.taps` mean only.
4. Emit `MANIFEST.json` on rotation; add a per-request opt-in (e.g.
   `X-Draft-Dump: 1`) if fleet traffic is ever in scope — v1 is
   dedicated-sampling-runs only.
5. Pilot: 10k tokens, dump on vs off, require < 5% throughput regression
   before any lane use (per `sampling-plan.md` §5).

## Fix 2026-12-30: `NotASideProgram` on dump-on + thinking

`Runner.windowOn` (`run.zig:365`) rejected all `c.glue` with
`error.NotASideProgram`. Decode slot ingests (`dspark_slots_ingest.zig`
`ingestRound`/`projRound`/`projCheck`) run through `windowOn`, so the
`glue.draft_dump` op from `mainProj` crashed both ranks (exit 70) on
thinking/decode rounds; prefill ingest via `window()` worked, hence dumps
appeared before the crash. Fix in `dump-hook.patch`: `windowOn` now rejects
only glue other than `glue.draft_dump`, and the three `windowOn` call sites
set `r.glue = .{ .ctx = x, .run = glueFn }` (the slots `glueFn` already
handled `draft_dump`). Verified live: thinking request HTTP 200 with dumps
growing — see `dump-collect-report.md` (image `da192a166f17`).

## UNVERIFIED anchor table

| Anchor | Status |
|---|---|
| `Ds.mainProj` `x` shape `K = len(dspark_targets) * D` | VERIFIED (0018) |
| `x` dtype bf16 at main-proj | VERIFIED — `dspark_emit.zig` `ingestProj` builds `taps` via `e.view(..., .bf16, &.{e.n, T}, ...)` before `mainProj` |
| `"w.taps"` bf16 `[n, 3 x hidden]` definition | VERIFIED as a comment (0054); writer UNVERIFIED |
| Tap layer indices / which 3 streams | UNVERIFIED |
| `d.st.tokens()` = target tokens at this site | UNVERIFIED (arg still downloaded as i32; wrong values corrupt targets) |
| `d.st.tokens()`, `d.i32s`, `e.glue` arg shapes | VERIFIED — `block.zig:378` `glue`, `dspark_emit.zig` `mainProj` callers |
| `block.Options` fields, `serve_knobs_apply` env reads | VERIFIED — `serve_knobs_apply.zig` bool/u32/?f64 env reads |
| `?[]const u8` env read form | VERIFIED unsupported — `serve_knobs_apply.zig` uses the tree's `env()` Get; `draft_dump.zig` uses `environment.rawText`. `std.process.getEnvVar` does not exist in Zig 0.17 |
| `environment_dsv41_rules` Rule entry | VERIFIED pattern (0054) |
| `glueFn` handler shape (`step`, `r`, `c`, `numel`, `r.tensorAddr`) | VERIFIED — `dspark_gpu_device.zig:161`, `dspark_slots_device.zig` `glueFn` |
| Device→host readback API (`Runner` D2H) | **VERIFIED — `cuda.DeviceBuffer.download` (cuda/memory.zig:205, driver download:123), `run.zig:183` tensorAddr, `hostStep` precedent** |
| Host file API | VERIFIED pattern — `std.Io.Dir.cwd().createFile(io, …)` / `writePositionalAll(io, …)` (cli/pull_tfq5.zig); `Dir.createDirPath` UNVERIFIED (no tree usage) |
| `hidden` = 5120, layers = 40 | Cited from `sampling-plan.md` / `config.json`, not from patches |
| Request-id / position source | UNVERIFIED |
