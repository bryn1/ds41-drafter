# TensorFold draft-dump Docker build — report

Date: 2026-12-29 (UTC). Host: spark-a (192.168.5.223, user `spark-a`).
Tag attempted: `tensorfold-dsv41:draft-dump-dev`

## Result: FAILED (VERIFIED)

- Build exit status: **1** (`~/tf-build/dump-build.exit` on spark-a: `BUILD_EXIT=1`)
- Final image: **none** — `docker images tensorfold-dsv41:draft-dump-dev` returns no rows.
- Existing service untouched: `dsv41-tensorfold.service` was not stopped or modified by this build (probed `inactive` before and after; build only).
- Log: `~/tf-build/dump-build.log` on spark-a.

## Setup (VERIFIED)

- `~/tf-build` reset: `git reset --hard`, `git clean -fd` (keeping scp'd `dump-hook.patch`),
  `git fetch --depth 1 origin 83b5b7f186570f74066f31454b43f499d54a8628`, detached checkout, HEAD verified.
- All 134 `~/tf-test/zig/patches-upstream/*.patch` applied in filename order, each `git apply --check` first — all passed.
- `dump-hook.patch` (scp'd from `drafter-build/dump-hook.patch`): `git apply --check` passed, applied on top. (Note: `git apply` acceptance does not prove the patch is well-formed — see failure.)
- Build: staged context = `zig/Dockerfile` + `patches-upstream/` + `dump-hook.patch` (sorts after `0135…`, so it applies last, inside the Dockerfile's patch loop — confirmed in log `#14 … applying …/dump-hook.patch`). Built detached via `nohup ~/tf-build/run-dump-build.sh`, logging to `~/tf-build/dump-build.log`, with args BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3, TF_REF=83b5b7f…, ZIG_VERSION=0.17.0, IMAGE_HASH=draft-dump. (Build caches reused; not `--no-cache`.)

## First failing step

Dockerfile step `[builder 7/7]` — `zig build dsv41-serve … -j4` (after `nvcc` fatbin, ~427 s in):

```
zig/src/families/deepseek_v41/draft_dump.zig:168:6: error: expected ',' after field
diff --git a/zig/src/families/deepseek_v41/dspark_emit.zig b/zig/src/families/deepseek_v41/dspark_emit.zig
      ^
error: 1 compilation errors
Build Summary: 255/260 steps succeeded (2 failed)
```

Root cause (VERIFIED by inspection): the applied `draft_dump.zig` line 168 is literally a
`diff --git …` header. The patch's new-file hunk declares `@@ -0,0 +1,168 @@` but the
generated patch carries one extra/misplaced line, so the next hunk's header leaked into the
new file. The patch needs regeneration/fixing (off-by-one in the draft_dump hunk) before any
rebuild. All other patches and the Dockerfile stages before step 7/7 passed (base, codecs,
Zig 0.17.0, xgrammar, TF fetch, all 135 patch applications).

## Log tail

```
#15 427.7 Build Summary: 255/260 steps succeeded (2 failed)
#15 ERROR: process "/bin/bash -c … zig build dsv41-serve …" did not complete successfully: exit code: 1
ERROR: failed to build: failed to solve: … exit code: 1
BUILD_EXIT=1
```

## Next action

Fix `dump-hook.patch` (regenerate the `draft_dump.zig` hunk so the file ends cleanly at its
last `}` and no `diff --git` line lands inside it), re-run the patch `--check`/apply pass, then
re-run the detached build. No deploy was attempted.

## dump-build2 — 2026-12-29 — FAILED (BUILD_EXIT=1)

- Host: spark-a (192.168.5.223), clone ~/tf-build @ 83b5b7f1, 134 patches-upstream + dump-hook.patch present.
- Build: detached via nohup ~/tf-build/run-dump-build.sh > ~/tf-build/dump-build2.log; tag tensorfold-dsv41:draft-dump-dev, base nvcr.io/nvidia/pytorch:26.07-py3, TF_REF=83b5b7f186570f74066f31454b43f499d54a8628, ZIG_VERSION=0.17.0.
- Patch application inside Docker: OK — all 134 patches + dump-hook.patch applied (`git apply --check` + `git apply` per patch, step #14 DONE 0.7s). Note: dump-hook.patch applies only AFTER the 134 patches (verified: `git apply --check` on pristine 83b5b7f fails; Dockerfile's sorted-glob order applies it last).
- Result: BUILD_EXIT=1 (~/tf-build/dump-build.exit). No image created: `docker images tensorfold-dsv41` shows only pre-existing dsv41-mul1-tp2-84df67098562 (03ea9508dbe8, 25.1GB). No draft-dump-dev image.
- First failing step: Dockerfile:104, builder step #15 (`zig build dsv41-serve`, ReleaseFast, -j4) — 255/260 steps succeeded, 2 failed. All 3 errors are in dump-hook.patch-added/changed code (Zig 0.17 API / enum mismatches):

```
zig/src/families/deepseek_v41/draft_dump.zig:135:30: error: @intCast must have a known result type
    const row_bytes: usize = @intCast(x_t.shape[1]) * 2;
zig/src/families/deepseek_v41/draft_dump.zig:135:30: note: use @as to provide explicit result type
zig/src/families/deepseek_v41/serve_knobs_apply.zig:78:37: error: root source file struct 'process' has no member named 'getEnvVar'
 f.opts.draft_dump_dir = std.process.getEnvVar("TF_DSV41_DRAFT_DUMP_DIR") catch null;
zig/src/platform/environment_dsv41_rules.zig:134:65: error: enum 'environment.Kind' has no member named 'bool'
    .{ .name = "TF_DSV41_DRAFT_DUMP", .scope = .dsv41, .kind = .bool, .forms = "drafter-training tap dump (default off; requires TF_DSV41_DRAFT_DUMP_DIR)" },
    note: pub const Kind = enum { u32, u64, size, percent, positive, device, segments, mib, bit_width, word, prompt, flag, toggle, real, positive_real, signed_real, range, path, parallel, names, pairs, word_set, pair, peers, layout };
error: 3 compilation errors
```
- Full log: ~/tf-build/dump-build2.log on spark-a (474 lines). No containers/services touched.

## Build 3 — 2026-12-30 (tf-dump-build3)

- Host: spark-a@192.168.5.223; baseline `~/tf-build` HEAD `d854f191`; fixed `dump-hook.patch` staged at `~/tf-test/zig/patches-upstream/dump-hook.patch`; three fixed lines verified present (`@as(usize, x_t.shape[1])`, `.kind = .flag`, `env("TF_DSV41_DRAFT_DUMP_DIR")`).
- Script: `~/tf-build/run-dump-build.sh` (recreated — it did not exist on spark-a; mirrors `scripts/prepare.sh` build block: TF_REF `83b5b7f186570f74066f31454b43f499d54a8628`, zig/Dockerfile, patches-upstream + dump-hook.patch, tag `tensorfold-dsv41:draft-dump-dev`).
- Log: `~/tf-build/dump-build3.log`. **BUILD_EXIT=1** (first failing step: builder stage #15, `zig build dsv41-serve`, at 374.4s).
- First failing error, verbatim:
  ```
  #15 374.4 zig/src/families/deepseek_v41/draft_dump.zig:135:50: error: expected type 'usize', found 'i64'
  #15 374.4     const row_bytes: usize = @as(usize, x_t.shape[1]) * 2;
  #15 374.4                                         ~~~~~~~~~^~~
  #15 374.4 zig/src/families/deepseek_v41/draft_dump.zig:135:50: note: unsigned 64-bit int cannot represent all possible signed 64-bit values
  ```
  Root cause (observed): `x_t.shape[1]` is `i64`; `@as(usize, …)` asserts rather than converts — the previous `@intCast` was the conversion. The "fixed" line needs `@intCast(usize, x_t.shape[1])` (or equivalent checked conversion).
- Image: `tensorfold-dsv41:draft-dump-dev` NOT created (`docker images` shows no such image).
- Running TensorFold service/containers untouched. No subagents spawned.

## Build 4 (2026-12-30) — FAILED

- Fix applied on spark-a ~/tf-build (baseline d854f191): zig/src/families/deepseek_v41/draft_dump.zig:135 changed to `const row_bytes: usize = @intCast(usize, x_t.shape[1]) * 2;`
- Patch regenerated: `git diff HEAD > /tmp/dump-hook.patch` (draft_dump.zig present via git add -N; patch contains the @intCast line), staged at ~/tf-test/zig/patches-upstream/dump-hook.patch and scp'd to this file's directory (dump-hook.patch).
- Patch verification: `git stash -u; git apply --check /tmp/dump-hook.patch; git stash pop` → CHECK_EXIT=0, working tree restored.
- Build: detached via ~/tf-build/run-dump-build.sh (~/tf-test/zig/Dockerfile, patches-upstream + dump-hook.patch, TF_REF=83b5b7f186570f74066f31454b43f499d54a8628, log ~/tf-build/dump-build4.log). Running TensorFold service/containers untouched.
- Build exit status: FAILED (docker build exit 1; log line 446 BUILD_EXIT=1). No tensorfold-dsv41:draft-dump-dev image produced (docker images grep draft: no match).
- First failing step: builder stage 15/15, `zig build dsv41-serve` (install tf-dsv41 / tensorfold-dsv41 compile).
- First error (verbatim):
  `zig/src/families/deepseek_v41/draft_dump.zig:135:30: error: expected 1 argument, found 2`
  `    const row_bytes: usize = @intCast(usize, x_t.shape[1]) * 2;`
  `error: 1 compilation errors` (Build Summary: 255/260 steps succeeded (2 failed))
- Root cause: Zig 0.17 @intCast takes exactly one argument (target type inferred from context); the prescribed two-argument form is invalid. Correct form is presumably `@intCast(x_t.shape[1])`.
- Log tail: `ERROR: failed to build: failed to solve: process "/bin/bash -c ... zig build dsv41-serve ..." did not complete successfully: exit code: 1` followed by BUILD_EXIT=1.

## Build 5 (2026-12-30) — FAILED

- Fix applied on spark-a ~/tf-build (baseline d854f191): zig/src/families/deepseek_v41/draft_dump.zig:135 changed to `const row_bytes: usize = @intCast(x_t.shape[1]) * 2;`
- Patch regenerated: `git add -N zig/src/families/deepseek_v41/draft_dump.zig`, `git diff HEAD > /tmp/dump-hook.patch` (277 lines; contains the new @intCast line), staged at ~/tf-test/zig/patches-upstream/dump-hook.patch and scp'd to this file's directory (dump-hook.patch, 15695 bytes).
- Patch verification: `git stash -u; git apply --check /tmp/dump-hook.patch; git stash pop` → CHECK_EXIT=0, POP_EXIT=0, working tree restored (first attempt failed only because `git stash -u` cannot stash an intent-to-add entry; after `git reset` the verification passed).
- Build: detached via ~/tf-build/run-dump-build.sh (~/tf-test/zig/Dockerfile, patches-upstream + dump-hook.patch, TF_REF=83b5b7f186570f74066f31454b43f499d54a8628, log ~/tf-build/dump-build5.log). Running TensorFold service/containers untouched. No subagents spawned.
- Build exit status: FAILED — BUILD_EXIT=1 in log.
- Final image: `docker images tensorfold-dsv41:draft-dump-dev` returns only the header (no image id/size; image not created).
- First failing step: builder stage #15, `zig build dsv41-serve` (compile exe tf-dsv41; repeated for tensorfold-dsv41).
- First error (verbatim):
  `zig/src/families/deepseek_v41/draft_dump.zig:135:30: error: @intCast must have a known result type`
      `    const row_bytes: usize = @intCast(x_t.shape[1]) * 2;`
      `    ^~~~~~~~~~~~~~~~~~~~~~`
      `zig/src/families/deepseek_v41/draft_dump.zig:135:30: note: use @as to provide explicit result type`
      `error: 1 compilation errors` (Build Summary: 255/260 steps succeeded (2 failed))
- Root cause: the one-argument `@intCast` cannot infer its result type when the cast result is multiplied by 2; the `const ...: usize` annotation does not propagate through the `*`. The prescribed one-argument form is therefore also invalid. Likely correct form: `@as(usize, @intCast(x_t.shape[1])) * 2` — NOT applied, per brief scope.
- Log tail: `ERROR: failed to build: failed to solve: process "/bin/bash -c ... zig build dsv41-serve ..." did not complete successfully: exit code: 1` followed by BUILD_EXIT=1.

## Build 6 (2026-12-30)

- Fix applied: zig/src/families/deepseek_v41/draft_dump.zig:135 -> `const row_bytes: usize = @as(usize, @intCast(x_t.shape[1])) * 2;` (verified via sed).
- Patch regenerated: `git diff HEAD > /tmp/dump-hook.patch`; stash/pop verify: STASH_EXIT=0, CHECK_EXIT=0, POP_EXIT=0. Staged at ~/tf-test/zig/patches-upstream/dump-hook.patch on spark-a and scp'd to /home/claudecode/agent-town-wt/drafter-build/drafter-build/dump-hook.patch.
- Build: detached run-dump-build.sh (TF_REF=83b5b7f186570f74066f31454b43f499d54a8628), log ~/tf-build/dump-build6.log.
- Build exit status: BUILD_EXIT=1 (BUILD_DONE_EXIT=0 is wrapper echo only). No image produced: `docker images tensorfold-dsv41:draft-dump-dev` -> no such image.
- First failing step: Docker builder stage #15 (`zig build dsv41-serve`), compile exe tf-dsv41. The line-135 error is gone; next error is at draft_dump.zig:91.
- First error verbatim:
  `zig/src/families/deepseek_v41/draft_dump.zig:91:40: error: missing struct field: items`
  `        var line: std.ArrayList(u8) = .{};`
  `zig/src/families/deepseek_v41/draft_dump.zig:91:40: note: missing struct field: capacity`
  `zig/src/families/deepseek_v41/draft_dump.zig:91:40: note: missing struct field: pointer_stability`
- Log tail: `ERROR: failed to build: failed to solve: process "/bin/bash -c ..." did not complete successfully: exit code: 1` / `BUILD_EXIT=1`.

## 2026-12-30 compile-loop (spark-a)

- Local Zig 0.17.0 installed from zig.linus.dev, SHA256 verified (9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8), extracted to ~/zig017.
- Local `zig build dsv41-serve` (Dockerfile invocation: -Dnvcc/-Ddsv41-nvcc=/usr/local/cuda/bin/nvcc, -Dtp-fatbin, -Dsm=121, -Doptimize=ReleaseFast, -j4): EXIT=0 on iteration 4.
  - Iter 1: draft_dump.zig:91 `std.ArrayList(u8) = .{}` missing fields items/capacity/pointer_stability -> changed to `.empty` (pattern from zig/src/cli/*).
  - Iter 2: `std.fmt.format(...)` no such member -> `line.writer(w.alloc).print(...)`.
  - Iter 3: ArrayList has no `writer` in 0.17 -> `line.print(w.alloc, ...)`.
  - Iter 4: EXIT=0 (binaries: tensorfold-dsv41 134M, tf-dsv41 80M in ~/tf-build/local-prefix/bin).
- Patch regenerated: `git diff HEAD > /tmp/dump-hook.patch` (277 lines); stash-push/pop verification CHECK_EXIT=0, POP_EXIT=0. Copied to ~/tf-test/zig/patches-upstream/dump-hook.patch and /home/claudecode/agent-town-wt/drafter-build/drafter-build/dump-hook.patch.
- Docker image tensorfold-dsv41:draft-dump-dev: BUILD_EXIT=0, log ~/tf-build/dump-build-final.log, TF_REF=83b5b7f186570f74066f31454b43f499d54a8628.
  - Image ID sha256:86eab7ad2f4b24897a8fb6805251641417176e861c18913113e979039b1be226, size 25,149,599,720 bytes (~25.1 GB).
