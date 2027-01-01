"""DS4.1 DFlash-style block drafter (pure PyTorch, no deps beyond torch).

Architecture (from dflash-2-architecture.md, adapted to DS4.1 dims):
  * 5 transformer layers, NON-CAUSAL (bidirectional) attention over a block
    of 16 positions, all predicted in one forward pass.
  * hidden_size = 5120 (DS4.1 target hidden), vocab = 129280.
  * Input conditioning: 5 target hidden-state taps (one per layer) projected
    by a single ``fc`` feature projection and added to the block embeddings.
    Block positions start as the mask token.
  * Two-tap dynamic depthwise convolution (kernel size 2, group size 16)
    before and after each attention and MLP sublayer:
        Conv(x)_t = k_{t,0} * x_t + k_{t,1} * x_{t-1}
    The kernel is a learned base plus a content-dependent correction, one
    correction per 16 channels.
  * Candidate selector: rank 256, top_k 16 per position. Adjacent-pair score
        S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>
    where U_t(b) is the drafter logit for candidate b, A/B are predecessor /
    successor codebooks, and H is a learned gate from the position hidden.
    Only the final greedy walk is sequential; all pair scores are parallel.

Forward interface
-----------------
    logits, hidden = model(tokens, taps)
    tokens: LongTensor [B, block_size]   (mask_token_id, or known prefix ids)
    taps:   Tensor [B, num_taps, target_hidden]  (one tap per drafter layer)

Training loss
-------------
    loss, parts = drafter_loss(model, tokens, taps, targets, selector_weight=...)
    targets: LongTensor [B, block_size]  (ground-truth next block)
    CE on every block position + pairwise ranking loss on adjacent gold
    pairs vs. one sampled negative successor per position.

``python3 drafter.py`` runs a CPU smoke test on synthetic taps with a small
config override and prints SMOKE_OK. The default config is the DS4.1 one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DrafterConfig:
    vocab_size: int = 129280
    hidden_size: int = 5120
    intermediate_size: int = 15360  # ~3x hidden (DS4.1-style MLP ratio)
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 160  # 5120 / 32
    num_taps: int = 5
    block_size: int = 16
    mask_token_id: int = 129279  # last id; set from the real tokenizer at load time
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    max_position_embeddings: int = 4096


def _rope(freqs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings. freqs: [T, head_dim/2], x: [B, H, T, head_dim]."""
    shape = (1, 1, freqs.shape[0], freqs.shape[1])  # [1, 1, T, d/2] for [B, H, T, d]
    cos = torch.cos(freqs).view(shape).to(x.dtype)
    sin = torch.sin(freqs).view(shape).to(x.dtype)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class DynamicDepthwiseConv(nn.Module):
    """Two-tap depthwise conv with content-dependent kernel correction.

    kernel[g, :] = base_kernel[g, :] + correction_g(x_t)   (per group g)
    output_t = k[t, 0] * x_t + k[t, 1] * x_{t-1}
    The first position's predecessor is x_0 itself (in inference the caller
    feeds the last verified token as position 0's predecessor representation;
    see DrafterModel.forward note).
    """

    def __init__(self, hidden_size: int, group_size: int = 16, kernel_size: int = 2):
        super().__init__()
        assert hidden_size % group_size == 0
        self.group_size = group_size
        self.kernel_size = kernel_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(self.num_groups, kernel_size))
        self.base_kernel.data[:, 0] = 1.0  # identity at init
        self.correction = nn.Linear(hidden_size, self.num_groups * kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H]
        corr = self.correction(x).view(x.shape[0], x.shape[1], self.num_groups, self.kernel_size)
        kernel = self.base_kernel[None, None] + corr  # [B, T, G, K]
        x_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        # Per-group kernel must multiply each group of channels: reshape to [B, T, G, gs].
        out = kernel[..., 0:1] * x.view(x.shape[0], x.shape[1], self.num_groups, self.group_size)
        out = out + kernel[..., 1:2] * x_prev.view(
            x_prev.shape[0], x_prev.shape[1], self.num_groups, self.group_size
        )
        return out.reshape(x.shape)


class Attention(nn.Module):
    def __init__(self, cfg: DrafterConfig):
        super().__init__()
        h, hd = cfg.num_attention_heads, cfg.head_dim
        self.num_heads, self.head_dim = h, hd
        self.num_kv_heads = cfg.num_key_value_heads
        self.q_proj = nn.Linear(cfg.hidden_size, h * hd, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(h * hd, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_norm_eps)
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2).float() / hd))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q); k = self.k_norm(k)
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(x.device))  # [T, hd/2]
        q, k = _rope(freqs, q), _rope(freqs, k)
        # Non-causal: no mask. Repeat KV heads for GQA.
        k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        q = q * (self.head_dim ** -0.5)
        scores = torch.matmul(q, k.transpose(-2, -1))
        attn = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: DrafterConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DrafterLayer(nn.Module):
    def __init__(self, cfg: DrafterConfig):
        super().__init__()
        self.attn_conv = DynamicDepthwiseConv(cfg.hidden_size, cfg.conv_group_size, cfg.conv_kernel_size)
        self.attn = Attention(cfg)
        self.mlp_conv = DynamicDepthwiseConv(cfg.hidden_size, cfg.conv_group_size, cfg.conv_kernel_size)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_conv(self.input_layernorm(x)))
        x = x + self.mlp(self.mlp_conv(self.post_attention_layernorm(x)))
        return x


class CandidateSelector(nn.Module):
    """Adjacent-pair scorer. See module docstring for the formula."""

    def __init__(self, cfg: DrafterConfig):
        super().__init__()
        self.rank = cfg.selector_rank
        self.hidden_projection = nn.Linear(cfg.hidden_size, cfg.selector_rank)
        self.predecessor_codebook = nn.Embedding(cfg.vocab_size, cfg.selector_rank)
        self.successor_codebook = nn.Embedding(cfg.vocab_size, cfg.selector_rank)
        # std 0.25 (was 0.02): pair dot <A*H, B> over rank 256 must be
        # O(1) to ever overturn logit gaps; at 0.02 it was ~0.006 and the
        # selector could never beat raw top-1 (audit Finding 4).
        nn.init.normal_(self.predecessor_codebook.weight, std=0.25)
        nn.init.normal_(self.successor_codebook.weight, std=0.25)

    def gate(self, hidden: torch.Tensor) -> torch.Tensor:
        """H(h_t): [B, T, rank]."""
        return self.hidden_projection(hidden)

    def pair_scores(self, hidden: torch.Tensor, logits: torch.Tensor,
                    prev_ids: torch.Tensor, next_ids: torch.Tensor) -> torch.Tensor:
        """Score adjacent pairs. prev/next: [..., P] token ids aligned to hidden positions.

        Returns [..., P].  S = U_t(b) + <A(a) * H(h_t), B(b)>
        """
        h = self.gate(hidden)                                    # [B, T, R]
        a = self.predecessor_codebook(prev_ids)                  # [..., P, R]
        b = self.successor_codebook(next_ids)                    # [..., P, R] or [..., P, K, R]
        # hidden must be broadcast to the pair axis: h is [B, T, R]; pairs are
        # taken at positions 0..T-2 (each pair starts at its predecessor pos).
        h_pairs = h[..., :-1, :] if h.shape[-2] == prev_ids.shape[-1] + 1 else h
        if b.ndim == a.ndim + 1:  # [B, T-1, K, R]: expand predecessor/hidden over K
            a = a.unsqueeze(-2); h_pairs = h_pairs.unsqueeze(-2)
        dot = (a * h_pairs).mul(b).sum(-1)                       # [B, T-1, P] or [B, T-1, K]
        # U_t(b): logit of successor b at the successor position (t+1).
        base = logits[..., 1:, :]
        if next_ids.ndim == prev_ids.ndim + 1:  # [B, T-1, K]: expand over K
            base = base.unsqueeze(-2).expand(*base.shape[:-1], next_ids.shape[-1], base.shape[-1])
        u = base.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
        return u + dot

    def select_topk(self, logits: torch.Tensor, k: int) -> torch.Tensor:
        """Per-position top-k candidate ids from the drafter logits: [B, T, k]."""
        return logits.topk(k, dim=-1).indices


class DrafterModel(nn.Module):
    def __init__(self, cfg: DrafterConfig | None = None):
        super().__init__()
        self.cfg = cfg or DrafterConfig()
        c = self.cfg
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        # fc feature projection: flattened taps -> hidden, broadcast over block.
        self.fc = nn.Linear(c.num_taps * c.hidden_size, c.hidden_size)
        # v2 autoregressive conditioning: prev-token embedding -> hidden.
        # Zero-init so a v2 model starts exactly as the v1 model did.
        self.prev_token_proj = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        nn.init.zeros_(self.prev_token_proj.weight)
        self.layers = nn.ModuleList(DrafterLayer(c) for _ in range(c.num_hidden_layers))
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.hidden_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        self.selector = CandidateSelector(c)

    def forward(self, tokens: torch.Tensor, taps: torch.Tensor,
                prev_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens: [B, block_size] Long; taps: [B, num_taps, hidden];
        prev_ids: [B, block_size] Long, token fed as predecessor for each
        position (j>0: previous token; j=0: prefix token, or mask when no
        prefix). -> (logits [B,T,V], hidden [B,T,H]).
        prev_ids=None: no prev-token conditioning (v1 behaviour)."""
        c = self.cfg
        assert tokens.shape[1] == c.block_size, f"expected block_size {c.block_size}, got {tokens.shape[1]}"
        assert taps.shape[1] == c.num_taps, f"expected {c.num_taps} taps, got {taps.shape[1]}"
        x = self.embed_tokens(tokens)                       # [B, T, H]
        cond = self.fc(taps.reshape(taps.shape[0], -1))     # [B, H]
        x = x + cond[:, None, :]
        if prev_ids is not None:
            assert prev_ids.shape == tokens.shape, f"prev_ids {prev_ids.shape} != tokens {tokens.shape}"
            prev_feat = self.prev_token_proj(self.embed_tokens(prev_ids.to(tokens.device)))
            # F-4: position 0 IS conditioned when a real prefix token is
            # supplied; zero it only when it is the mask (no prefix).
            # FIX (mask zeroing): zero prev_feat for ANY mask_token_id
            # predecessor, at every position -- future positions in the
            # draft_block walk still hold mask and must not receive
            # embed(mask) projection. Never zero a non-mask prefix.
            prev_feat[prev_ids == c.mask_token_id] = 0
            x = x + prev_feat
        for layer in self.layers:
            x = layer(x)
        hidden = self.hidden_norm(x)
        logits = self.lm_head(self.norm(x))
        return logits, hidden

    @torch.no_grad()
    def draft_block(self, prefix_token: int, taps: torch.Tensor,
                    top_k: int | None = None) -> torch.Tensor:
        """Self-feeding sequential walk: position j>0 is fed the model's own
        previous chosen token via prev_ids. One forward per position, so the
        prev-token conditioning is exact (no stale logits). Device-aware.
        Returns the drafted block [block_size] of token ids."""
        top_k = top_k or self.cfg.selector_top_k
        device = taps.device
        tokens = torch.full((1, self.cfg.block_size), self.cfg.mask_token_id, dtype=torch.long, device=device)
        prev_ids = torch.full_like(tokens, self.cfg.mask_token_id)
        prev_ids[0, 0] = prefix_token  # F-4: wire prefix into position 0
        chosen = torch.empty(self.cfg.block_size, dtype=torch.long, device=device)
        prev_id = torch.tensor([prefix_token], dtype=torch.long, device=device)
        for t in range(self.cfg.block_size):
            if t > 0:
                prev_ids[0, t] = chosen[t - 1]
            logits, hidden = self(tokens, taps, prev_ids)
            candidates = self.selector.select_topk(logits[:, t:t + 1], top_k)[0, 0]  # [k]
            if t == 0:
                # t==0 pair-score: predecessor is the external prefix
                # token, gated on hidden[:, 0] (position 0). Masked when
                # prefix is mask_token_id (no predecessor) -> raw top-1.
                if prefix_token == self.cfg.mask_token_id:
                    nxt = int(candidates[0])
                else:
                    _h = self.selector.gate(hidden[:, 0:1])  # [1, 1, R]
                    _a = self.selector.predecessor_codebook(prev_id.view(1, 1))  # [1,1,R]
                    _b = self.selector.successor_codebook(candidates.view(1, -1))  # [1,k,R]
                    _dot = (_a * _h).mul(_b).sum(-1)  # [1,k]
                    _base = logits[:, 0].gather(-1, candidates.view(1, -1).expand(1, -1))
                    nxt = int(candidates[int(torch.argmax(_base + _dot, dim=-1)[0])])
            else:
                # Score candidates as successors of prev_id at position t:
                # the only adjacent pair is (t-1 -> t). Pass exactly that
                # two-position window, so pair_scores' base (logits[..., 1:])
                # is logits[:, t] -- the successor position -- and its
                # h[:-1] gate is hidden[:, t-1], the predecessor position.
                # Passing the full block instead made base [1, T-1, V]
                # (15 pairs) while the candidate axis had top_k entries,
                # crashing whenever top_k > T - 1 (e.g. the default 16).
                scores = self.selector.pair_scores(
                    hidden[:, t - 1:t + 1], logits[:, t - 1:t + 1],
                    prev_id.view(1, 1), candidates.view(1, 1, top_k),
                )[0, 0]  # [k]
                nxt = int(candidates[int(torch.argmax(scores))])
            chosen[t] = nxt
            prev_id = torch.tensor([nxt], dtype=torch.long, device=device)
        return chosen


def _selector_pick(model: DrafterModel, hidden: torch.Tensor, logits: torch.Tensor,
                   prev_ids: torch.Tensor, candidates: torch.Tensor,
                   t: int, top_k: int) -> torch.Tensor:
    """Batched draft_block selection at position t. candidates: [B, k].
    t==0: gate on hidden[:,0], predecessor = prev_ids[:,0] (prefix/mask).
    t>0: pair_scores over 2-position window (hidden/logits t-1:t+1),
    predecessor = prev_ids[:,t:t+1] -- the value fed into the forward at position t (walk_prev[:,t] == walk_picks[:,t-1], the token chosen at t-1; draft_block: prev_id, the just-chosen token). NOT prev_ids[:,t-1:t] (the predecessor-of-predecessor)."""
    if t == 0:
        mask = prev_ids[:, 0] == model.cfg.mask_token_id
        h = model.selector.gate(hidden[:, 0:1])                    # [B,1,R]
        a = model.selector.predecessor_codebook(prev_ids[:, :1])   # [B,1,R]
        b = model.selector.successor_codebook(candidates)          # [B,k,R]
        dot = (a * h).mul(b).sum(-1)                               # [B,k]
        base = logits[:, 0].unsqueeze(1).expand(-1, candidates.shape[-1], -1).gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
        pick = torch.where(mask, torch.zeros_like(candidates[:, :1]), (base + dot).argmax(-1, keepdim=True))
        return candidates.gather(-1, pick)
    scores = model.selector.pair_scores(
        hidden[:, t - 1:t + 1], logits[:, t - 1:t + 1],
        prev_ids[:, t:t + 1], candidates.unsqueeze(1),
    )[:, 0]  # [B, k]
    return candidates.gather(-1, scores.argmax(-1, keepdim=True))


def selector_ranking_loss(model: DrafterModel, hidden: torch.Tensor,
                          logits: torch.Tensor, targets: torch.Tensor,
                          generator: torch.Generator | None = None,
                          hard_k: int = 16,
                          prev_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Candidate-set selection loss (same scoring as draft_block inference).

    For each adjacent pair t -> t+1, the candidate set is exactly the
    inference candidate set: top-hard_k (16) by logits at the successor
    position t+1 -- NO gold appended. When gold is not in the top-16
    for a pair, that pair is EXCLUDED (masked) from the loss; gold is
    a positive only for pairs where it is in the candidate set. This
    matches draft_block, which picks argmax(pair_scores) over top-16
    only. Loss = cross-entropy over pair_scores over the masked
    top-16 candidate sets. generator retained for API compatibility.
    """
    if targets.shape[1] < 2:
        return torch.zeros((), device=targets.device)
    # prev_ids (when given) are the ACTUAL predecessors fed to the forward
    # that produced hidden/logits -- e.g. the self-fed walk's picks, not
    # gold. Gold is only used for gold_next (the positive).
    # prev_ids[j] is the token fed INTO position j, so for pair i -> i+1 the
    # predecessor is prev_ids[:, i+1] (i.e. prev_ids[:, 1:]); [:, :-1] would be
    # the token fed into position i. Fallback targets[:, :-1] is correct
    # for teacher-forced gold (prev_ids is None).
    prev = prev_ids[:, 1:] if prev_ids is not None else targets[:, :-1]
    gold_next = targets[:, 1:]
    k = min(hard_k, logits.shape[-1])
    cand = logits[:, 1:].topk(k, dim=-1).indices  # [B, T-1, k]
    in_k = (cand == gold_next.unsqueeze(-1)).any(-1)  # [B, T-1]
    gold_pos = (cand == gold_next.unsqueeze(-1)).long().argmax(-1)  # [B, T-1]
    scores = model.selector.pair_scores(hidden, logits, prev, cand)  # [B, T-1, k]
    if not bool(in_k.any()):
        return scores.sum() * 0.0
    return F.cross_entropy(scores[in_k], gold_pos[in_k])


def drafter_loss(model: DrafterModel, tokens: torch.Tensor, taps: torch.Tensor,
                 targets: torch.Tensor, selector_weight: float = 1.0,
                 generator: torch.Generator | None = None,
                 prefixes: torch.Tensor | None = None,
                 gold_mix: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    # Prefix at position 0 (real preceding target token when supplied,
    # else mask) -- trained exactly as val/inference use it. Positions
    # j>0 see gold targets[j-1] by default (teacher forcing).
    prev_ids = torch.full_like(targets, model.cfg.mask_token_id)
    if prefixes is not None:
        prev_ids[:, 0] = prefixes.to(targets.device)
    if targets.shape[1] > 1:
        prev_ids[:, 1:] = targets[:, :-1]
    if gold_mix < 1.0:
        # Sequential self-fed walk mirroring draft_block (batched): for
        # t in 0..T-1, run a forward with prev_ids built from previous
        # positions' SELECTOR picks (not argmax), pick via the same
        # selector/pair-score path as draft_block, append to prev_ids.
        # Under no_grad (picks are conditioning, not a differentiable
        # path). Then ONE gradient forward on a mix: per position j>0,
        # gold prev with prob gold_mix else the walk's pick. CE and the
        # selector loss are computed on THAT forward, whose prev_ids
        # are the walk's picks -- so the selector is trained on its own
        # drafts, not only gold predecessors.
        with torch.no_grad():
            walk_prev = torch.full_like(targets, model.cfg.mask_token_id)
            if prefixes is not None:
                walk_prev[:, 0] = prefixes.to(targets.device)
            walk_picks = torch.empty_like(targets)
            for t in range(targets.shape[1]):
                if t > 0:
                    walk_prev[:, t] = walk_picks[:, t - 1]
                _l, _h = model(tokens, taps, walk_prev)
                _cand = model.selector.select_topk(_l[:, t:t + 1], model.cfg.selector_top_k)[:, 0, :]
                walk_picks[:, t] = _selector_pick(model, _h, _l, walk_prev, _cand, t, model.cfg.selector_top_k)[:, 0]
        if targets.shape[1] > 1:
            rand = torch.rand(walk_prev[:, 1:].shape, generator=generator,
                              device=targets.device)
            use_gold = rand < gold_mix
            prev_ids[:, 1:] = torch.where(use_gold, targets[:, :-1], walk_picks[:, :-1])
    logits, hidden = model(tokens, taps, prev_ids)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    sel = selector_ranking_loss(model, hidden, logits, targets, generator=generator,
                                prev_ids=prev_ids)
    total = ce + selector_weight * sel
    return total, {"ce": float(ce.detach()), "selector": float(sel.detach())}


def _smoke_test() -> None:
    torch.manual_seed(0)
    cfg = DrafterConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_taps=3,
        block_size=8, selector_rank=32, selector_top_k=4, mask_token_id=255,
    )
    model = DrafterModel(cfg)
    B = 2
    tokens = torch.full((B, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
    taps = torch.randn(B, cfg.num_taps, cfg.hidden_size)
    targets = torch.randint(0, cfg.vocab_size - 1, (B, cfg.block_size))
    loss, parts = drafter_loss(model, tokens, taps, targets, selector_weight=1.0)
    assert loss.requires_grad and torch.isfinite(loss), loss
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    logits, hidden = model(tokens, taps)
    assert logits.shape == (B, cfg.block_size, cfg.vocab_size), logits.shape
    assert hidden.shape == (B, cfg.block_size, cfg.hidden_size), hidden.shape
    assert model.selector.select_topk(logits, cfg.selector_top_k).shape == (B, cfg.block_size, cfg.selector_top_k)
    draft = model.draft_block(7, taps[:1])
    assert draft.shape == (cfg.block_size,) and set(draft.tolist()) <= set(range(cfg.vocab_size)), draft
    n_params = sum(p.numel() for p in model.parameters())
    print(f"smoke: params={n_params} ce={parts['ce']:.3f} selector={parts['selector']:.3f} draft={draft.tolist()}")
    print("SMOKE_OK")


if __name__ == "__main__":
    _smoke_test()
