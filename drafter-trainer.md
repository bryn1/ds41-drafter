# DS4.1 DFlash-style block drafter — design notes

Pure PyTorch (only dependency: `torch`). Files: `drafter.py` (model),
`train.py` (trainer). No quantization, no target-model code, no data
pipeline — the tap dump is a separate, unbuilt hook (see sampling-plan.md).

## What was copied, what was adapted

From the verified DFlash-2 research (`dflash-2-architecture.md`):

| Aspect | Glimmer DFlash2 | This model |
|---|---|---|
| Layers / attention | 5, non-causal, sliding window 2048 | 5, non-causal over the block only |
| Hidden / vocab | 6656 / 202048 | 5120 / 129280 (DS4.1) |
| Taps | 5, evenly spaced | 5, same pattern (layer ids to be set from the dump) |
| Feature projection | `fc` | `fc`: Linear(5·5120 → 5120), broadcast over block |
| Block | 16, mask-token inputs | 16, mask-token inputs |
| Two-tap dynamic conv | k=2, group 16, before/after attn+MLP | same, `DynamicDepthwiseConv` |
| Selector | rank 256, top_k 16, `S_t(a,b)=U_t(b)+⟨A(a)⊙H(h_t),B(b)⟩` | same formula, `CandidateSelector` |
| LM head | UNVERIFIED (separate vs shared) | separate `lm_head`, untied |

Unverified in the source research and **not assumed here beyond the
formula**: exact tap distribution into layers (here: one joint `fc` over all
5 taps, matching "5 taps projected via an fc feature projection"), conv
predecessor semantics at position 0 (here: `x_0` itself; in inference the
last verified token's representation should be fed as position 0's
predecessor — TODO when wiring the engine hook), and the selector training
objective (here: pairwise ranking vs. one sampled negative; the reference
checkpoint's objective is UNVERIFIED).

## Training objective

`drafter_loss` = CE on every block position (targets are the target's own
post-sampling tokens, per sampling-plan §3 on-policy) + `selector_weight` ×
pairwise ranking loss on adjacent gold pairs vs. one uniform negative
successor. The ranking loss trains the selector's A/B codebooks and gate
jointly with the backbone; no distillation/KL term (UNVERIFIED for the
reference, omitted).

## Hyperparameters (defaults)

Model: hidden 5120, intermediate 15360 (~3×), 32 heads × 160 head_dim,
8 KV heads, RoPE θ=500000, RMSNorm ε=1e-5, block 16, 5 layers.
Training: AdamW (lr 1e-4, β=(0.9,0.95), wd 0.1), OneCycle, warmup 100,
grad-clip 1.0, bf16 autocast on CUDA, batch 32 blocks, selector weight 1.0.
These are starting points, not measured: no acceptance-rate measurement
exists for DS4.1 yet; tune on acceptance, not just loss (sampling-plan
§3 flags the 2k×1k corpus shape as a starting guess).

## Data format

`train.py`'s docstring is the contract (sampling-plan §4 left the
position→block mapping open). In short: shard dir with `hidden.bin`
`[n, 5, 5120]` BF16 + `targets.u32` `[n]` + `meta.jsonl` + `MANIFEST.json`;
example at start `i` predicts `targets[i:i+16]` from `hidden[i]`.

## Run

```bash
pip install torch           # CPU wheel works for the smoke test
python3 drafter.py          # CPU smoke test -> SMOKE_OK
python3 train.py --synthetic --steps 5 --device cpu   # loop check, no data

# GB10 (CUDA):
python3 train.py --data /path/to/drafter-data/v1/<date> \
    --epochs 1 --batch-size 32 --lr 1e-4 \
    --out runs/ds41-drafter.pt --device cuda
```

CUDA notes: bf16 autocast is enabled automatically on CUDA; the full
default model is ~2–3B params (vocab embedding + lm_head dominate:
2 × 129280 × 5120 ≈ 1.3B), so plan for ≥24 GB VRAM at batch 32 with
AdamW states (params + 2 moments ≈ 3× model bytes in fp32 master if you
add mixed-precision master weights — current code keeps fp32 master weights
and bf16 autocast only, so budget ~4× param bytes). Checkpoint is a plain
`torch.save` of `{config, state_dict}`.

## Known limits

- No quantization (reference is W4A16; train dense, quantize later).
- No sliding-window attention (block-only, T=16 — the window is irrelevant
  at block scale).
- `draft_block` scores candidates with a duplicated hidden context for the
  pair; fine for a greedy walk, replace with a proper two-position scoring
  call when the engine hook lands.
- `mask_token_id` default (129279) is a placeholder; set from the real
  DS4.1 tokenizer before training on real shards.
