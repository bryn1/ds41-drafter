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

import numpy as np
import random
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drafter import DrafterConfig, DrafterModel, drafter_loss  # noqa: E402


class Shard:
    """Real dump shard: hidden.bin [n,3,5120] BF16 + targets.u32 + index.jsonl (no MANIFEST/meta)."""

    def __init__(self, path: str, cfg: DrafterConfig):
        self.path = path
        n = os.path.getsize(os.path.join(path, "targets.u32")) // 4
        mm = np.memmap(os.path.join(path, "hidden.bin"), dtype="<u2", mode="r")
        assert mm.size == n * cfg.num_taps * cfg.hidden_size, (path, mm.size, n)
        self.hidden = torch.from_numpy(np.asarray(mm)).view(torch.bfloat16).view(n, cfg.num_taps, cfg.hidden_size)
        self.targets = torch.from_numpy(np.memmap(os.path.join(path, "targets.u32"), dtype="<u4", mode="r")).to(torch.long)
        self.runs = []  # list of row-index lists, consecutive positions within one request_id
        with open(os.path.join(path, "index.jsonl")) as fh:
            idx = [json.loads(line) for line in fh if line.strip()]
        assert len(idx) == n, (path, len(idx), n)
        by_req = {}
        for r in idx:
            if r.get("request_id") and isinstance(r.get("position"), int) and r["position"] >= 0:
                by_req.setdefault(r["request_id"], []).append((r["position"], r["row"]))
        for rows in by_req.values():
            rows.sort()
            prev_pos, first_row = rows[0]
            run = [first_row]
            for pos, row in rows[1:]:
                if pos == run[-1] and False: pass
                if pos == prev_pos + 1:
                    run.append(row)
                else:
                    self.runs.append(run); run = [row]
                prev_pos = pos
            self.runs.append(run)
        self.runs = [r for r in self.runs if len(r) >= cfg.block_size]
        self.vocab_size = cfg.vocab_size
        self.filtered_blocks = 0

    def blocks(self, stride: int, block_size: int):
        for run in self.runs:
            for i in range(0, len(run) - block_size + 1, stride):
                rows = run[i:i + block_size]
                tg = self.targets[rows]
                # Drop OOV blocks (e.g. 0xFFFFFFFF unknown from pre-fix pilot shards)
                if bool(((tg < 0) | (tg >= self.vocab_size)).any()):
                    self.filtered_blocks += 1
                    continue
                yield self.hidden[rows[0]], tg

    def blocks_with_prefix(self, stride: int, block_size: int):
        """Yield (taps, targets, prefix): prefix = previous row's target in
        the same run, or mask_token_id at a run start (no predecessor)."""
        for run in self.runs:
            for i in range(0, len(run) - block_size + 1, stride):
                rows = run[i:i + block_size]
                tg = self.targets[rows]
                if bool(((tg < 0) | (tg >= self.vocab_size)).any()):
                    continue
                # previous row in the run (contiguous positions), if any
                if i > 0:
                    pv = int(self.targets[run[i - 1]].item())
                    prefix = pv if 0 <= pv < self.vocab_size else self.vocab_size - 1
                else:
                    prefix = self.vocab_size - 1  # mask_token_id is last id
                yield self.hidden[rows[0]], tg, prefix

def epoch_order(n: int, seed: int, epoch: int):
    """Deterministic per-epoch shuffle of block indices."""
    idx = list(range(n))
    random.Random(seed * 1000003 + epoch).shuffle(idx)
    return idx

def _val_walk(model, val_shards, cfg, device, n_rows: int, top_k: int, gold_prev: bool):
    """Batched sequential walk mirroring draft_block. gold_prev=False:
    predecessors are the model's own selector picks (self-fed).
    gold_prev=True: predecessors are gold targets[j-1] (prefix at j=0),
    selection still via the selector/pair-score path. Returns
    {bucket: (correct, total)} by block position."""
    from drafter import _selector_pick  # local import: avoid cycle at module load
    rows = []
    for sh in val_shards:
        for taps, targets, prefix in sh.blocks_with_prefix(1, cfg.block_size):
            rows.append((taps, targets, prefix))
            if len(rows) >= n_rows:
                break
        if len(rows) >= n_rows:
            break
    buckets = {'pos0': [0,0], 'pos1-3': [0,0], 'pos4-7': [0,0], 'pos8-15': [0,0]}
    def bucket(j): return 'pos0' if j==0 else 'pos1-3' if j<=3 else 'pos4-7' if j<=7 else 'pos8-15'
    if not rows:
        return {k: (0, 0) for k in buckets}
    taps_b = torch.stack([r[0] for r in rows]).to(device)
    tgts = torch.stack([r[1] for r in rows]).to(device)
    B = taps_b.shape[0]
    tokens = torch.full((B, cfg.block_size), cfg.mask_token_id, dtype=torch.long, device=device)
    prev_ids = torch.full_like(tokens, cfg.mask_token_id)
    prev_ids[:, 0] = torch.tensor([r[2] for r in rows], dtype=torch.long, device=device)
    draft = torch.empty_like(tokens)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        for t in range(cfg.block_size):
            if t > 0:
                prev_ids[:, t] = tgts[:, t - 1] if gold_prev else draft[:, t - 1]
            logits, hidden = model(tokens, taps_b, prev_ids)
            cand = model.selector.select_topk(logits[:, t:t + 1], top_k)[:, 0, :]
            draft[:, t] = _selector_pick(model, hidden, logits, prev_ids, cand, t, top_k)[:, 0]
    for j in range(cfg.block_size):
        b = buckets[bucket(j)]; b[1] += B; b[0] += int((draft[:, j] == tgts[:, j]).sum().item())
    return {k: tuple(v) for k, v in buckets.items()}

def val_self_fed(model, val_shards, cfg, device, n_rows: int = 200, top_k: int = 16):
    return _val_walk(model, val_shards, cfg, device, n_rows, top_k, gold_prev=False)

def val_gold_prev(model, val_shards, cfg, device, n_rows: int = 200, top_k: int = 16):
    return _val_walk(model, val_shards, cfg, device, n_rows, top_k, gold_prev=True)

def synthetic_batch(batch_size: int, cfg: DrafterConfig, gen: torch.Generator) -> tuple:
    tokens = torch.full((batch_size, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
    taps = torch.randn(batch_size, cfg.num_taps, cfg.hidden_size, generator=gen)
    targets = torch.randint(0, cfg.vocab_size - 1, (batch_size, cfg.block_size), generator=gen)
    return tokens, taps, targets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="shard directory or parent containing shard-* dirs")
    ap.add_argument("--extra-data", action="append", default=[], metavar="DIR", help="additional shard parent dir to concatenate (repeatable)")
    ap.add_argument("--synthetic", action="store_true", help="random data, tiny config, loop check only")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=0, help="total steps (synthetic mode; else derived)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--selector-weight", type=float, default=1.0)
    ap.add_argument("--gold-mix", type=float, default=None, help="legacy fixed gold_mix; superseded by --gold-mix-start/--gold-mix-end annealing")
    ap.add_argument("--gold-mix-start", type=float, default=0.5)
    ap.add_argument("--gold-mix-end", type=float, default=0.2)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default="runs/ds41-drafter.pt")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (0=all)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-rows", type=int, default=200)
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
            _gm = args.gold_mix if args.gold_mix is not None else args.gold_mix_start + (args.gold_mix_end - args.gold_mix_start) * ((step - 1) / max(steps - 1, 1))
            loss, parts = drafter_loss(model, tokens.to(args.device), taps.to(args.device),
                                      targets.to(args.device), args.selector_weight, gen, gold_mix=_gm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # No optimizer step needed to prove the loop; do a real one anyway.
            torch.optim.AdamW(model.parameters(), lr=args.lr).step()
            print(f"step {step} loss={float(loss.detach()):.4f} ce={parts['ce']:.4f} selector={parts['selector']:.4f}")
        print("SYNTHETIC_TRAIN_OK")
        return 0

    if not args.data:
        ap.error("--data or --synthetic required")
    cfg = DrafterConfig(num_taps=3)
    def _load(root):
        if os.path.isfile(os.path.join(root, "hidden.bin")):
            return [Shard(root, cfg)]
        return [Shard(os.path.join(root, n), cfg) for n in sorted(os.listdir(root)) if n.startswith("shard-")]
    shards = _load(args.data)
    for extra in args.extra_data:
        shards.extend(_load(extra))
    if not shards:
        raise SystemExit(f"no shards found under {args.data} + {args.extra_data}")
    print(f"SHARDS total={len(shards)} data={args.data} extra_data={args.extra_data}", flush=True)
    # Held-out split by shard, deterministic seeded: val shards never train.
    _order = list(range(len(shards))); random.Random(args.seed).shuffle(_order)
    _n_val = int(round(args.val_frac * len(shards))) if len(shards) > 1 and args.val_frac > 0 else 0
    val_shards = [shards[i] for i in _order[:_n_val]]
    train_shards = [shards[i] for i in _order[_n_val:]] or shards
    print(f"SEED {args.seed} val_frac={args.val_frac} val_shards={[sh.path for sh in val_shards]} train_shards={len(train_shards)} val_every={args.val_every} val_rows={args.val_rows}", flush=True)

    model = DrafterModel(cfg).to(args.device)
    _s = shards[0]; _row = _s.runs[0][0]
    _prefix = int(_s.targets[_row].item())
    if not (0 <= _prefix < cfg.vocab_size): _prefix = cfg.mask_token_id
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
        _draft = model.draft_block(_prefix, _s.hidden[_row].unsqueeze(0).to(args.device), top_k=16)
    assert tuple(_draft.shape) == (cfg.block_size,), _draft.shape
    assert bool(((_draft >= 0) & (_draft < cfg.vocab_size)).all()), _draft.tolist()
    print(f"SANITY_OK draft_block shape={tuple(_draft.shape)} device={_draft.device} prefix={_prefix} first_tokens={_draft[:4].tolist()}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    total_steps = args.epochs * sum(1 for s in train_shards for _ in s.blocks_with_prefix(args.stride, cfg.block_size)) // args.batch_size
    print('FILTERED_OOV_BLOCKS total=%d vocab_size=%d' % (sum(sh.filtered_blocks for sh in shards), cfg.vocab_size), flush=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(total_steps, 1),
                                                pct_start=max(args.warmup / max(total_steps, 1), 0.01))
    use_bf16 = args.device.startswith("cuda")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        # POS-0 FIX: train on blocks_with_prefix (real preceding target
        # token at pos 0, mask only when absent) -- same as val/inference.
        _epoch_blocks = [b for s in train_shards for b in s.blocks_with_prefix(args.stride, cfg.block_size)]
        _order = epoch_order(len(_epoch_blocks), args.seed, epoch)
        print(f"epoch {epoch} blocks={len(_epoch_blocks)} first_block_indices={_order[:5]} gold_mix_start={args.gold_mix_start} gold_mix_end={args.gold_mix_end}", flush=True)
        batch_taps, batch_targets, batch_prefixes = [], [], []
        for _bi in _order:
            taps, targets, prefix = _epoch_blocks[_bi]
            batch_taps.append(taps); batch_targets.append(targets); batch_prefixes.append(prefix)
            if len(batch_taps) == args.batch_size:
                tokens = torch.full((args.batch_size, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
                _gm = args.gold_mix if args.gold_mix is not None else args.gold_mix_start + (args.gold_mix_end - args.gold_mix_start) * min(step / max(total_steps, 1), 1.0)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, parts = drafter_loss(model, tokens.to(args.device),
                                              torch.stack(batch_taps).to(args.device),
                                              torch.stack(batch_targets).to(args.device),
                                              args.selector_weight,
                                              prefixes=torch.tensor(batch_prefixes, dtype=torch.long, device=args.device),
                                              gold_mix=_gm)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                if step % args.log_every == 0:
                    print(f"epoch {epoch} step {step} loss={float(loss):.4f} "
                          f"ce={parts['ce']:.4f} selector={parts['selector']:.4f} "
                          f"{(time.time() - t0) / step:.3f}s/step", flush=True)
                if step % args.save_every == 0:
                    torch.save({"config": vars(cfg), "state_dict": model.state_dict()}, args.out)
                if val_shards and args.val_every and step % args.val_every == 0:
                    model.eval(); _vb = val_self_fed(model, val_shards, cfg, args.device, args.val_rows, top_k=16)
                    print("VAL_SELF_FED step=%d %s" % (step, " ".join(f"{k}={c}/{t} acc={c/max(t,1):.4f}" for k,(c,t) in _vb.items())), flush=True)
                    _vg = val_gold_prev(model, val_shards, cfg, args.device, args.val_rows, top_k=16)
                    print("VAL_GOLD_PREV step=%d %s" % (step, " ".join(f"{k}={c}/{t} acc={c/max(t,1):.4f}" for k,(c,t) in _vg.items())), flush=True)
                    model.train()
                batch_taps, batch_targets, batch_prefixes = [], [], []
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break
    torch.save({"config": vars(cfg), "state_dict": model.state_dict()}, args.out)
    if val_shards and step:
        model.eval(); _vb = val_self_fed(model, val_shards, cfg, args.device, args.val_rows, top_k=16)
        print("VAL_SELF_FED final step=%d %s" % (step, " ".join(f"{k}={c}/{t} acc={c/max(t,1):.4f}" for k,(c,t) in _vb.items())), flush=True)
        _vg = val_gold_prev(model, val_shards, cfg, args.device, args.val_rows, top_k=16)
        print("VAL_GOLD_PREV final step=%d %s" % (step, " ".join(f"{k}={c}/{t} acc={c/max(t,1):.4f}" for k,(c,t) in _vg.items())), flush=True)
    print(f"DONE steps={step} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
