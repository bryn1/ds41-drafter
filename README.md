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

Training in progress (1 epoch, ~2.34M dump rows, 5 efforts: low/medium/high/xhigh/max).
Engine integration: CUDA forward + W4 + call-plan dispatch implemented and parity-verified
on synthetic checkpoints (GPU/CPU q diff < 1e-3). Real-checkpoint parity and acceptance
eval pending the trained checkpoint.
