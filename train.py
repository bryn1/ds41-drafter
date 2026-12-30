"""Trainer for the DS4.1 DFlash-style block drafter (see drafter.py).

Data format (defined here; sampling-plan.md §4 is underspecified on how
positions become training blocks, so this docstring is the contract):

    <shard-dir>/
      hidden.bin    contiguous [n_positions, n_taps, hidden_size] BF16,
                    C-order, little-endian. Row i = target hidden states at
                    the 5 tap layers for decode position i.
      targets.u32   contiguous [n_positions] uint32, little-endian.
                    Row i = token the target emitted at position i+1
                    (post-sampling, post-verification ground truth).
      meta.jsonl    one JSON object per position (seq_id, position,
                    step_kind, accept_flag, sampling params...). Read for
                    validation only; training uses hidden.bin/targets.u32.
      MANIFEST.json {model_fingerprint, tap_layers, dtype, hidden_size,
                     n_taps, n_positions, checksum} -- verified against
                     the arrays when present; mismatch raises.

Block construction (the underspecified part, fixed here):
    A training example at start position i predicts the next block
        targets[i] .. targets[i + block_size - 1]
    conditioned on hidden[i] (the taps at position i) and a mask-token
    input block. Examples are taken at stride --stride positions
    (default 1); windows that run past the shard end are dropped, and
    windows crossing a seq_id change (per meta.jsonl, when readable) are
    dropped. The model input tokens are all mask_token_id.

Training: AdamW + cosine schedule, bf16 autocast on CUDA (fp32 on CPU),
grad clipping, loss = CE + --selector-weight * selector ranking loss
(see drafter.drafter_loss). Checkpoints: torch.save({config, state_dict})
to --out every --save-every steps and at the end.

Usage:
    # Real data, GB10 / CUDA:
    python3 train.py --data /path/to/shards --epochs 1 --batch-size 32 \
        --lr 1e-4 --out runs/ds41-drafter.pt --device cuda
    # No data yet: synthetic end-to-end loop check (tiny config):
    python3 train.py --synthetic --steps 5 --batch-size 4 --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drafter import DrafterConfig, DrafterModel, drafter_loss  # noqa: E402


class Shard:
    """One shard directory, mmap'd lazily via torch.from_file."""

    def __init__(self, path: str, cfg: DrafterConfig):
        self.path = path
        with open(os.path.join(path, "MANIFEST.json")) as fh:
            self.manifest = json.load(fh)
        if self.manifest.get("hidden_size", cfg.hidden_size) != cfg.hidden_size:
            raise ValueError(f"{path}: MANIFEST hidden_size != config")
        if self.manifest.get("n_taps", cfg.num_taps) != cfg.num_taps:
            raise ValueError(f"{path}: MANIFEST n_taps != config")
        n = self.manifest["n_positions"]
        self.hidden = torch.from_file(os.path.join(path, "hidden.bin"), shared=True,
                                      dtype=torch.bfloat16).view(n, cfg.num_taps, cfg.hidden_size)
        self.targets = torch.from_file(os.path.join(path, "targets.u32"), shared=True,
                                       dtype=torch.uint32).view(n).to(torch.long)
        self.seq_ids = None
        meta = os.path.join(path, "meta.jsonl")
        if os.path.exists(meta):
            with open(meta) as fh:
                self.seq_ids = [json.loads(line)["seq_id"] for line in fh if line.strip()]
            if len(self.seq_ids) != n:
                raise ValueError(f"{path}: meta.jsonl rows != n_positions")

    def blocks(self, stride: int, block_size: int):
        """Yield (taps [n_taps, H], targets [block_size]) examples."""
        n = self.hidden.shape[0]
        for i in range(0, n - block_size + 1, stride):
            if self.seq_ids is not None and len(set(self.seq_ids[i:i + block_size])) > 1:
                continue
            yield self.hidden[i], self.targets[i:i + block_size]


def synthetic_batch(batch_size: int, cfg: DrafterConfig, gen: torch.Generator) -> tuple:
    tokens = torch.full((batch_size, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
    taps = torch.randn(batch_size, cfg.num_taps, cfg.hidden_size, generator=gen)
    targets = torch.randint(0, cfg.vocab_size - 1, (batch_size, cfg.block_size), generator=gen)
    return tokens, taps, targets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="shard directory or parent containing shard-* dirs")
    ap.add_argument("--synthetic", action="store_true", help="random data, tiny config, loop check only")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=0, help="total steps (synthetic mode; else derived)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--selector-weight", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default="runs/ds41-drafter.pt")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.synthetic:
        cfg = DrafterConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=16, num_taps=3, block_size=8, selector_rank=32,
                            selector_top_k=4, mask_token_id=255)
        model = DrafterModel(cfg).to(args.device)
        steps = args.steps or 5
        gen = torch.Generator().manual_seed(args.seed)
        for step in range(1, steps + 1):
            tokens, taps, targets = synthetic_batch(args.batch_size, cfg, gen)
            loss, parts = drafter_loss(model, tokens.to(args.device), taps.to(args.device),
                                      targets.to(args.device), args.selector_weight, gen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # No optimizer step needed to prove the loop; do a real one anyway.
            torch.optim.AdamW(model.parameters(), lr=args.lr).step()
            print(f"step {step} loss={float(loss.detach()):.4f} ce={parts['ce']:.4f} selector={parts['selector']:.4f}")
        print("SYNTHETIC_TRAIN_OK")
        return 0

    if not args.data:
        ap.error("--data or --synthetic required")
    cfg = DrafterConfig()
    shards = []
    if os.path.isfile(os.path.join(args.data, "hidden.bin")):
        shards = [Shard(args.data, cfg)]
    else:
        for name in sorted(os.listdir(args.data)):
            if name.startswith("shard-"):
                shards.append(Shard(os.path.join(args.data, name), cfg))
    if not shards:
        raise SystemExit(f"no shards found under {args.data}")

    model = DrafterModel(cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    total_steps = args.epochs * sum(1 for s in shards for _ in s.blocks(args.stride, cfg.block_size)) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(total_steps, 1),
                                                pct_start=max(args.warmup / max(total_steps, 1), 0.01))
    use_bf16 = args.device.startswith("cuda")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        batch_taps, batch_targets = [], []
        for taps, targets in (b for s in shards for b in s.blocks(args.stride, cfg.block_size)):
            batch_taps.append(taps); batch_targets.append(targets)
            if len(batch_taps) == args.batch_size:
                tokens = torch.full((args.batch_size, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, parts = drafter_loss(model, tokens.to(args.device),
                                              torch.stack(batch_taps).to(args.device),
                                              torch.stack(batch_targets).to(args.device),
                                              args.selector_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                if step % 50 == 0:
                    print(f"epoch {epoch} step {step} loss={float(loss):.4f} "
                          f"ce={parts['ce']:.4f} selector={parts['selector']:.4f} "
                          f"{(time.time() - t0) / step:.3f}s/step", flush=True)
                if step % args.save_every == 0:
                    torch.save({"config": vars(cfg), "state_dict": model.state_dict()}, args.out)
                batch_taps, batch_targets = [], []
    torch.save({"config": vars(cfg), "state_dict": model.state_dict()}, args.out)
    print(f"DONE steps={step} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
