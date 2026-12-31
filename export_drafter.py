#!/usr/bin/env python3
"""Export a trained DS4.1 block drafter (drafter.py) to safetensors + manifest.

Contract (see drafter-integration.md):
  * Input: torch.save checkpoint {"config": dict, "state_dict": OrderedDict}
    as written by train.py (train.py:178,180), or a bare state_dict.
  * Output: <out>.safetensors (pure-stdlib writer; no `safetensors` package
    required) + <out>.manifest.json. Tensor names are the PyTorch state_dict
    keys VERBATIM (no renaming) so the Zig loader maps them 1:1.
  * Dense mode (default): every tensor cast to bf16, except 1-D norm /
    base_kernel tensors kept in fp32 (they are < 2 MB total; avoids a
    precision cliff in RMSNorm gains at load time).
  * --w4: Linear weights (2-D, in_features % 128 == 0, excluding the
    vocab-sized lm_head/embed_tokens) are packed as symmetric INT4,
    low nibble first, with one bf16 scale per (out_row, group of 128 in).
    Emitted as <key>.qdata (uint8), <key>.scale (bf16), <key>.meta
    (json string in manifest: {"quant":"w4","group":128,"symmetric":true}).
    UNVERIFIED: the Zig W4 dequant kernel does not exist yet
    (see drafter-integration.md, remaining kernel work K4).
  * --smoke: build a randomly-initialized model with the trained config
    shape (num_taps=3, hidden 64 for speed), export to a temp dir,
    re-read the file header, verify dense round-trip of one tensor,
    print file size + every key shape, and exit non-zero on any mismatch.

Usage:
  python3 export_drafter.py --ckpt ~/drafter-ckpt/ds41-drafter-epoch1.pt \
      --out drafter.safetensors [--w4]
  python3 export_drafter.py --smoke
"""
from __future__ import annotations

import argparse, hashlib, json, struct, sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from drafter import DrafterConfig, DrafterModel  # noqa: E402

DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32}
# Names that must stay dense even in W4 mode (vocab-sized / embedding tables).
W4_EXCLUDE_SUFFIXES = ("embed_tokens.weight", "lm_head.weight",
                       "predecessor_codebook.weight", "successor_codebook.weight")
W4_GROUP = 128


def bf16_bytes(t: torch.Tensor) -> bytes:
    # NumPy has no bf16 dtype: bf16 is the high half of fp32; view via int16.
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return bf16_bytes(t)


def pack_w4(w: torch.Tensor) -> tuple[bytes, bytes]:
    """Symmetric INT4 per (row, group of 128). Returns (qdata, scale) bytes."""
    w = w.detach().to(torch.float32)
    out_f, in_f = w.shape
    assert in_f % W4_GROUP == 0
    w = w.reshape(out_f, -1, W4_GROUP)
    scale = (w.abs().amax(dim=-1).clamp(min=1e-12) / 7.0)          # [out, groups]
    q = torch.clamp(torch.round(w / scale.unsqueeze(-1)), -8, 7).to(torch.int8)
    q = q.reshape(out_f, -1)
    lo = (q & 0xF).to(torch.uint8); hi = ((q >> 4) & 0xF).to(torch.uint8)
    packed = lo | (hi << 4)
    return packed.numpy().tobytes(), bf16_bytes(scale)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]],
                      metadata: dict) -> None:
    """Minimal safetensors writer: 8-byte LE header length + JSON header + blobs."""
    header: dict[str, dict] = {}
    offset = 0
    for name, (dtype, shape, blob) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
    header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for _, _, blob in tensors.values():
            f.write(blob)


def export(state_dict, config: dict, out: Path, w4: bool) -> dict:
    # v2 compatibility: checkpoints predating prev_token_proj (e.g. pilot100)
    # get a zero-init prev_token_proj.weight (hidden x hidden, from fc.weight).
    if "prev_token_proj.weight" not in state_dict and "fc.weight" in state_dict:
        h = state_dict["fc.weight"].shape[0]
        state_dict = dict(state_dict)
        state_dict["prev_token_proj.weight"] = torch.zeros(h, h)
        print("NOTE: prev_token_proj.weight absent (pre-v2 checkpoint); inserted zero-init default")
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    quant: dict[str, dict] = {}
    for name, t in state_dict.items():
        t = t.detach().cpu()
        if w4 and t.dim() == 2 and t.shape[1] % W4_GROUP == 0 and not any(
                name.endswith(s) for s in W4_EXCLUDE_SUFFIXES):
            qd, sc = pack_w4(t)
            tensors[name + ".qdata"] = ("U8", [t.shape[0], t.shape[1] // 2], qd)
            tensors[name + ".scale"] = ("BF16", [t.shape[0], t.shape[1] // W4_GROUP], sc)
            quant[name] = {"quant": "w4", "group": W4_GROUP, "symmetric": True,
                           "orig_shape": list(t.shape)}
        elif t.dtype in (torch.float32, torch.bfloat16) and t.numel() <= 5120 and t.dim() == 1:
            tensors[name] = ("F32", list(t.shape), t.to(torch.float32).contiguous().numpy().tobytes())
        else:
            tensors[name] = ("BF16", list(t.shape), to_bf16_bytes(t))
    write_safetensors(out, tensors, {
        "format_version": "1", "quantization": "w4a16" if w4 else "dense-bf16",
        "num_taps": config.get("num_taps"), "hidden_size": config.get("hidden_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "block_size": config.get("block_size"),
    })
    manifest = {"safetensors": str(out), "file_size_bytes": out.stat().st_size,
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                "config": config, "quantization": quant,
                "tensors": {k: {"dtype": v[0], "shape": v[1]} for k, v in tensors.items()}}
    mpath = out.with_suffix(".manifest.json")
    mpath.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_checkpoint(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "state_dict" in ck:
        return ck["state_dict"], ck.get("config", {})
    return ck, {}


def smoke() -> int:
    import tempfile
    cfg = DrafterConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=16, num_taps=3,
                        block_size=8, selector_rank=32, selector_top_k=4,
                        mask_token_id=255)
    torch.manual_seed(0)
    model = DrafterModel(cfg)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "smoke.safetensors"
        man = export(model.state_dict(), vars(cfg), out, w4=False)
        # Re-read header only and verify a dense tensor round-trips.
        with open(out, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        assert "__metadata__" in header and header["__metadata__"]["num_taps"] == "3"
        name = "fc.weight"
        o, e = header[name]["data_offsets"]
        with open(out, "rb") as f:
            f.seek(8 + hlen + o); raw = f.read(e - o)
        got = torch.frombuffer(bytearray(raw), dtype=torch.int16).view(torch.bfloat16).reshape(
            header[name]["shape"]).float()
        want = model.state_dict()[name].float()
        assert torch.allclose(got, want, atol=1e-2), "dense bf16 round-trip mismatch"
        print(f"SMOKE_OK file={out} size_bytes={man['file_size_bytes']} "
              f"manifest={out.with_suffix('.manifest.json')}")
        for k, v in man["tensors"].items():
            print(f"  {k}: dtype={v['dtype']} shape={v['shape']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--out")
    ap.add_argument("--w4", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    if not a.ckpt or not a.out:
        ap.error("--ckpt and --out required (or --smoke)")
    sd, cfg = load_checkpoint(Path(a.ckpt))
    man = export(sd, cfg, Path(a.out), w4=a.w4)
    print(f"EXPORTED {a.out} size_bytes={man['file_size_bytes']} "
          f"tensors={len(man['tensors'])} quantized={len(man['quantization'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
