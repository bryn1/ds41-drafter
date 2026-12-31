# ds41-drafter

Learned **block drafter** for DeepSeek-V4.1-Flash-1214 (DS4.1) on
[TensorFold](https://github.com/ashhart/TensorFold), in the style of the
DFlash-2 "assistant" shipped with Muse Glimmer 1.5 / QEngine.

- 5-layer **non-causal** (bidirectional) transformer, hidden 5120, block 16
- Conditioned on **3 target hidden-state taps** (bf16) via an `fc` feature projection
- Candidate selector (rank 256, top-k 16) over adjacent pairs
- Two-tap dynamic depthwise conv (group 16) before/after attention and MLP
- Full-softmax `q_t` per position for exact Maximal Coupling verification
- Trained **from scratch** (QAD-style) on on-policy dumps from the quantized
  EXL3 2.92 bpw target — no pretrained base model

## Layout

- `drafter.py` — model + loss (CE on block positions + selector ranking loss)
- `train.py` — shard loader (`hidden.bin` / `targets.u32` / `index.jsonl`), AdamW + OneCycle
- `export_drafter.py` — PyTorch → safetensors exporter (dense bf16, optional W4 group-128)
- `dump-hook.patch` — TensorFold patch that dumps DSpark tap hidden states + target
  tokens to disk, gated by `TF_DSV41_DRAFT_DUMP` (off by default)
- `drafter.zig` — engine-side weight loading / drafting interface
- `drafter-trainer.md`, `drafter-integration.md`, `dump-hook.md` — design docs

## Status

**V2 in progress (2026-12-31):** autoregressive prev-token conditioning + hard-negative selector + mixed corpus (generic + taskgate dumps) + held-out self-fed eval. Code audited: see `acceptance-diagnosis.md`. First run interrupted after audit (engine lacked prev-token path); fixed and restarted.

**V1 — Trained + deployed (2026-12-31).** 1 epoch, 23,357 steps, 2.34M dump rows, 5 efforts.
Real-checkpoint GPU/CPU parity: dense diff 1.0e-5, W4 diff 1.6e-6 (gate 1e-3).
Deployed on TensorFold (`tensorfold-dsv41:dsv41-drafter`, image sha256 `eab1e09d…`):
acceptance **74.4%** vs DSpark baseline 73.2%; throughput ×1 **64.2** (vs 54.0), ×4 114.8 (vs 114.1), ×8 136.5 (vs 146.2) tok/s.
T=0 quality test: byte-identical output with vs without the learned drafter — lossless VERIFIED.
