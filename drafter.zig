// drafter.zig — Zig skeleton for the DS4.1 learned block drafter.
//
// STATUS: UNIMPLEMENTED. This file defines the weight-load and
// forward-pass interface stubs only. The kernel math (K1–K5 in
// drafter-integration.md §8) is NOT written. Do not pretend it works:
// every entry point below either returns error.Unimplemented or
// panics via @panic("UNIMPLEMENTED: ..."). It exists so the caller
// sites (dspark_emit.zig, lanes.zig) have a stable contract to wire
// against while kernels are implemented.
//
// Contract (from drafter-integration.md):
//   * Weights: safetensors + .manifest.json from export_drafter.py,
//     PyTorch state_dict keys verbatim, bf16 dense (1-D norms fp32),
//     optional W4 packed Linear weights (.qdata/.scale).
//   * Input: taps bf16 [3 x 5120] from w.taps (reshape [3,5120],
//     flatten C-order exactly like drafter.py:240), prefix token id.
//   * Output: drafted block [16] u32 + per-position proposal
//     distribution q_t (softmax over lm_head logits, option (a)).

const std = @import("std");

pub const Config = struct {
    hidden_size: usize = 5120,
    num_taps: usize = 3,
    num_hidden_layers: usize = 5,
    num_attention_heads: usize = 32,
    num_key_value_heads: usize = 8,
    head_dim: usize = 160,
    intermediate_size: usize = 15360,
    vocab_size: usize = 129280,
    block_size: usize = 16,
    selector_rank: usize = 256,
    selector_top_k: usize = 16,
    rope_theta: f32 = 500000.0,
    rms_norm_eps: f32 = 1e-5,
    quant: enum { dense, w4 } = .dense,
};

pub const errorSet = error{
    Unimplemented,
    ManifestMismatch,
    TensorMissing,
    BadQuantMode,
    BadMagic,
};

/// A loaded tensor: raw bytes + dtype + shape. Ownership: allocator.
pub const Tensor = struct {
    dtype: enum { bf16, f32, u8 },
    shape: []const usize,
    data: []const u8,
};

pub const Weights = struct {
    tensors: std.StringHashMap(Tensor),
    /// sha256 hex from the manifest (verification only).
    manifest_sha256: []const u8,

    pub fn deinit(self: *Weights, alloc: std.mem.Allocator) void {
        // UNIMPLEMENTED: free tensor buffers / map.
        _ = self;
        _ = alloc;
        @panic("UNIMPLEMENTED: Weights.deinit");
    }
};

/// Load + validate a drafter export. MUST check manifest
/// num_taps/hidden_size/block_size against `cfg` and reject on
/// mismatch (error.ManifestMismatch), and check `quant` against the
/// manifest's quantization table (error.BadQuantMode).
/// UNIMPLEMENTED: no safetensors parsing is written yet.
pub fn load(alloc: std.mem.Allocator, path: []const u8, cfg: Config) errorSet!Weights {
    _ = alloc;
    _ = path;
    _ = cfg;
    return error.Unimplemented;
}

pub const DraftOutput = struct {
    /// [block_size] chosen token ids, in block order.
    block: [16]u32,
    /// Per-position proposal distribution: softmax over lm_head
    /// logits. UNIMPLEMENTED storage; Phase 1 needs this for EMC.
    // TODO(K3): define q layout (e.g. []f32 [block_size][vocab_size]
    // or top-k sparse form) once §4.3 option (a) is confirmed.
};

/// One full draft: embed(mask) + fc(taps), 5 non-causal layers,
/// lm_head, then the selector walk (top_k=16, pair scoring at
/// positions (t, t+1) — NOT the duplicated-context hack in
/// drafter.py:265).
/// UNIMPLEMENTED: no kernel math is written.
pub fn draftBlock(
    w: *const Weights,
    cfg: Config,
    prefix_token: u32,
    taps_bf16: [* const u8], // [num_taps * hidden_size] bf16, C-order
) errorSet!DraftOutput {
    _ = w;
    _ = cfg;
    _ = prefix_token;
    _ = taps_bf16;
    return error.Unimplemented;
}
