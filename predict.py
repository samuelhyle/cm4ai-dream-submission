"""Container entrypoint for CM4AI-DREAM predictions (supports UNet and Vermeer).

Reads the JSON manifest produced by ~{write_json(inputs)} and writes one
512x512 uint8 grayscale PNG per record to predictions/<prediction_id>.png.

Inputs per record:
  prediction_id, microtubules_image, nucleus_image, er_image,
  fasta_file, mask_image (optional)

Offline: all encoders (ESM-2 for UNet; ESM-C 600M for Vermeer) and the VQ
tokenizer for Vermeer are loaded from local directories inside the container.
No network calls at runtime.

Seeds: default is a time/date-based random seed per the challenge contract;
pass --seed to override for reproducible tests.
"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image


def _load_png(path: str | Path) -> np.ndarray:
    """Load reference or mask image as 2D float32 in [0, 255] (PNG/TIFF safe)."""
    with Image.open(path) as img:
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = arr.astype(np.float32)
    if arr.max() > 255.0:
        arr = np.round(arr / 257.0).clip(0, 255)
    elif arr.max() <= 1.0:
        arr = arr * 255.0
    return arr


def _read_fasta_sequences(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    seqs: list[str] = []
    cur: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur).upper())
                cur = []
        else:
            cur.append(line)
    if cur:
        seqs.append("".join(cur).upper())
    clean = []
    for s in seqs:
        s = "".join(ch for ch in s.upper() if not ch.isspace()).rstrip("*")
        clean.append(s if s else "X")
    return clean or ["X"]


def _resolve_weights(weights_path: Path, work_dir: Path) -> tuple[Path, Path | None]:
    """Return (checkpoint_path, esm_dir_or_None) from weights file or ZIP/TAR bundle."""
    suffix = weights_path.suffix.lower()
    if suffix in (".pt", ".pth", ".ckpt"):
        return weights_path, None

    if suffix == ".zip" or zipfile.is_zipfile(weights_path):
        with zipfile.ZipFile(weights_path) as zf:
            names = zf.namelist()
            preferred = [n for n in names if n == "model.pt"]
            pt_names = [n for n in names if n.endswith(".pt")]
            ckpt_member = preferred[0] if preferred else (pt_names[0] if pt_names else None)
            if ckpt_member is None:
                raise SystemExit(f"Weights ZIP {weights_path} has no .pt checkpoint")
            zf.extract(ckpt_member, work_dir)
            ckpt_path = work_dir / ckpt_member
            esm_names = [n for n in names if n.startswith("esm2/") and not n.endswith("/")]
            if esm_names:
                for n in esm_names:
                    zf.extract(n, work_dir)
                return ckpt_path, work_dir / "esm2"
            return ckpt_path, None

    if tarfile.is_tarfile(weights_path):
        with tarfile.open(weights_path) as tf:
            members = tf.getmembers()
            pt_members = [m for m in members if m.isfile() and m.name.endswith(".pt")]
            preferred = [m for m in pt_members if m.name == "model.pt"]
            chosen = preferred[0] if preferred else (pt_members[0] if pt_members else None)
            if chosen is None:
                raise SystemExit(f"Weights TAR {weights_path} has no .pt checkpoint")
            tf.extract(chosen, work_dir, filter="data")
            ckpt_path = work_dir / chosen.name
            esm_members = [m for m in members if m.isfile() and m.name.startswith("esm2/")]
            if esm_members:
                for m in esm_members:
                    tf.extract(m, work_dir, filter="data")
                return ckpt_path, work_dir / "esm2"
            return ckpt_path, None

    return weights_path, None


def _auto_batch_size(device: str, kind: str) -> int:
    if device != "cuda":
        return 4
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if kind == "vermeer":
        if vram_gb >= 20:
            return 32
        return 16
    # UNet
    if vram_gb >= 35:
        return 32
    if vram_gb >= 20:
        return 16
    return 8


def _to_uint8_path(arr01: np.ndarray, size: int, resample) -> Path | Image.Image:
    u8 = (arr01 * 255.0).round().clip(0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="L")
    return im.resize((size, size), resample)


# ---------------------------------------------------------------------------
# Vermeer inference path
# ---------------------------------------------------------------------------

def run_vermeer_predictions(
    engine,
    records: list[dict],
    out_dir: Path,
    esm_embed_fn: Callable[[list[str]], np.ndarray],
    temperature: float = 1.0,
    top_k: int = 2000,
    top_p: float = 1.0,
    cfg_scale: float = 1.0,
    batch_size: int = 32,
    device: str = "cuda",
) -> None:
    """Generate protein predictions using a VermeerEngine.

    esm_embed_fn(sequences: list[str]) -> (n_residues_total, esm_dim) np.ndarray
    (concatenated per-residue embeddings for multi-record FASTAs).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    esm_cache: dict[str, np.ndarray] = {}

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        refs_256 = []
        esm_list = []

        for rec in chunk:
            # Load uint8 0..255 then resize to 256x256 (matches Vermeer training prep)
            nuc = _load_png(rec["nucleus_image"])
            mt = _load_png(rec["microtubules_image"])
            er = _load_png(rec["er_image"])
            refs_ch = []
            for ch in (nuc, mt, er):
                u8 = ch.round().clip(0, 255).astype(np.uint8)
                r = np.asarray(
                    Image.fromarray(u8, mode="L").resize((256, 256), Image.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                refs_ch.append(r)
            # Channel order: [nucleus, microtubules, er] -> matches Vermeer
            refs_256.append(np.stack(refs_ch, axis=0))

            seqs = _read_fasta_sequences(rec["fasta_file"])
            key = "\n".join(seqs)
            if key not in esm_cache:
                esm_cache[key] = esm_embed_fn(seqs)
            esm_list.append(esm_cache[key])

        refs_t = torch.from_numpy(np.stack(refs_256)).to(device)
        p256 = engine.generate_protein(
            refs_t,
            esm_list,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            cfg_scale=cfg_scale,
            seed=None,  # uses global RNG (seeded once at startup -> varies per seed & per run)
        ).detach().float().cpu().numpy()  # (B, 256, 256) in [0, 1]

        for rec, arr in zip(chunk, p256):
            img = _to_uint8_path(arr, 512, Image.BICUBIC)
            img.save(out_dir / f"{rec['prediction_id']}.png", format="PNG")

        print(f"Predicted {min(start + batch_size, len(records))}/{len(records)}", flush=True)


def _run_vermeer(args, device: str, ckpt_path: Path, records: list[dict], out_dir: Path) -> None:
    from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast
    from models.vermeer_wrapper import VermeerEngine
    from models.sequence_encoder import sanitize_sequence

    engine = VermeerEngine(
        ckpt_path=ckpt_path,
        vq_ckpt_path=args.vq_weights,
        model_type="ca_esm_embed_full",
        esm_dim=1152,
        device=device,
        repo_root=args.vermeer_repo,
        train_mode=False,
    )

    esmc_dir = Path(args.esmc_model_path)
    if not esmc_dir.exists():
        raise SystemExit(
            f"ESM-C weights not found offline at {esmc_dir}. "
            "Bake ESM-C into the container image or pass --esmc-model-path."
        )
    try:
        esm_tok = AutoTokenizer.from_pretrained(str(esmc_dir), local_files_only=True)
    except Exception:  # noqa: BLE001
        esm_tok = PreTrainedTokenizerFast(
            tokenizer_file=str(esmc_dir / "tokenizer.json"),
            bos_token="<cls>", cls_token="<cls>", eos_token="<eos>",
            unk_token="<unk>", pad_token="<pad>", mask_token="<mask>",
        )
    try:
        esm_model = AutoModel.from_pretrained(
            str(esmc_dir), local_files_only=True, dtype=torch.float32
        ).eval().to(device)
    except TypeError:
        esm_model = AutoModel.from_pretrained(
            str(esmc_dir), local_files_only=True, torch_dtype=torch.float32
        ).eval().to(device)

    def esm_embed_fn(seqs: list[str]) -> np.ndarray:
        # Concatenate per-residue embeddings across FASTA records (multi-gene safe)
        parts = []
        for raw in seqs:
            s = sanitize_sequence(raw)
            L = len(s)
            inputs = esm_tok([s], return_tensors="pt", padding=True, truncation=True, max_length=1024)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                out = esm_model(**inputs, output_hidden_states=True)
            h_full = out.last_hidden_state[0] if getattr(out, "last_hidden_state", None) is not None else out.hidden_states[-1][0]
            h = h_full[1:-1] if h_full.shape[0] == L + 2 else h_full[:L]
            parts.append(h.float().cpu().numpy())
        return np.concatenate(parts, axis=0)

    batch_size = args.batch_size if args.batch_size > 0 else _auto_batch_size(device, "vermeer")
    print(f"Vermeer inference: temperature={args.temperature} top_k={args.top_k} cfg_scale={args.cfg_scale} batch={batch_size}")
    run_vermeer_predictions(
        engine, records, out_dir, esm_embed_fn,
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
        cfg_scale=args.cfg_scale, batch_size=batch_size, device=device,
    )


# ---------------------------------------------------------------------------
# UNet inference path
# ---------------------------------------------------------------------------

def _run_unet(args, device: str, ckpt_path: Path, esm_from_zip: Path | None, records: list[dict], out_dir: Path) -> None:
    from models.model import ProteinLocalizationModel
    from models.sequence_encoder import sanitize_sequence

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = ProteinLocalizationModel.from_config(config, device=device).to(device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    if device == "cuda":
        model.unet.to(memory_format=torch.channels_last)
    model.eval()

    esm_dir = Path(args.esm_model_path)
    if not esm_dir.exists() and esm_from_zip is not None:
        esm_dir = esm_from_zip
    if not esm_dir.exists():
        raise SystemExit(
            f"ESM-2 model not found offline at {esm_dir}. "
            "Bake ESM-2 into the Docker image or include esm2/ in the weights ZIP."
        )

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(esm_dir), local_files_only=True)
    esm_model = AutoModel.from_pretrained(str(esm_dir), local_files_only=True).eval().to(device)

    seq_dim = model.seq_dim

    @torch.no_grad()
    def encode_sequences(seqs: list[str]) -> np.ndarray:
        seqs_clean = [sanitize_sequence(s) for s in seqs] or ["X"]
        embeddings = np.zeros((len(seqs_clean), seq_dim), dtype=np.float32)
        bs = 8
        for start in range(0, len(seqs_clean), bs):
            chunk = seqs_clean[start : start + bs]
            encoded = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            encoded = {k: v.to(device) for k, v in encoded.items()}
            hidden = esm_model(**encoded).last_hidden_state
            attn = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * attn).sum(dim=1) / attn.sum(dim=1).clamp(min=1)
            embeddings[start : start + len(chunk)] = pooled.cpu().numpy()
        return embeddings

    seq_cache: dict[str, np.ndarray] = {}
    batch_size = args.batch_size if args.batch_size > 0 else _auto_batch_size(device, "unet")
    print(f"UNet inference: steps={args.num_steps} cfg_scale={args.cfg_scale} batch={batch_size}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        refs_list, mask_list, seq_embs = [], [], []

        for rec in chunk:
            mt = _load_png(rec["microtubules_image"]) / 255.0
            nuc = _load_png(rec["nucleus_image"]) / 255.0
            er = _load_png(rec["er_image"]) / 255.0
            refs_list.append(np.stack([nuc, mt, er], axis=0))

            mask_path = rec.get("mask_image")
            if mask_path:
                m = (_load_png(mask_path) > 127).astype(np.float32)[None, :, :]
            else:
                m = np.ones((1,) + mt.shape, dtype=np.float32)
            mask_list.append(m)

            seqs = _read_fasta_sequences(rec["fasta_file"])
            key = "\n".join(seqs)
            if key not in seq_cache:
                vecs = encode_sequences(seqs)
                seq_cache[key] = vecs.mean(axis=0)
            seq_embs.append(seq_cache[key])

        refs_t = torch.from_numpy(np.stack(refs_list)).to(device)
        mask_t = torch.from_numpy(np.stack(mask_list)).to(device)
        seq_t = torch.from_numpy(np.stack(seq_embs)).to(device)

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            preds = model.generate(
                refs_t, mask_t, seq_t, num_steps=args.num_steps,
                eta=args.eta, cfg_scale=args.cfg_scale, device=device,
            ).float()

        preds_np = (preds.detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        for rec, arr in zip(chunk, preds_np):
            Image.fromarray(arr[0], mode="L").save(out_dir / f"{rec['prediction_id']}.png", format="PNG")
        print(f"Predicted {min(start + batch_size, len(records))}/{len(records)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-manifest", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="predictions")
    parser.add_argument("--model-family", default="auto", choices=("auto", "unet", "vermeer"))
    parser.add_argument("--num-steps", type=int, default=50, help="DDIM sampling steps (UNet)")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM stochasticity (UNet)")
    parser.add_argument("--cfg-scale", type=float, default=1.0, help="Classifier-free guidance scale")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (Vermeer)")
    parser.add_argument("--top-k", type=int, default=2000, help="Top-k filtering (Vermeer)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus filtering (Vermeer)")
    parser.add_argument("--batch-size", type=int, default=0, help="Inference batch size (0 = auto)")
    parser.add_argument("--seed", type=int, default=None, help="Seed (default: time/date-based)")
    parser.add_argument("--esm-model-path", default="/opt/esm2", help="Local ESM-2 dir (UNet)")
    parser.add_argument("--esmc-model-path", default="/opt/esmc600m", help="Local ESM-C 600M dir (Vermeer)")
    parser.add_argument("--vq-weights", default="/opt/vq/vq_ds16_c2i.pt", help="Local VQ tokenizer weights (Vermeer)")
    parser.add_argument("--vermeer-repo", default="/opt/vermeer", help="Local Vermeer source dir")
    args = parser.parse_args()

    # Challenge contract: seeds default to a time and date based value.
    if args.seed is None:
        import secrets
        seed = (int(time.time() * 1000) ^ secrets.randbits(32) ^ (os.getpid() << 16)) % (2**31 - 1)
    else:
        seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    print(f"Prediction seed: {seed}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    work_dir = Path(tempfile.mkdtemp(prefix="cm4ai_weights_"))
    ckpt_path, esm_from_zip = _resolve_weights(Path(args.weights), work_dir)

    family = args.model_family
    if family == "auto":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        st = ck.get("model", ck) if isinstance(ck, dict) else ck
        if (isinstance(ck, dict) and ck.get("model_family") == "vermeer") or (
            isinstance(st, dict) and any("tok_embeddings_extended.weight" in k for k in st)
        ):
            family = "vermeer"
        else:
            family = "unet"
        del ck
    print(f"Model family: {family}")

    records = json.loads(Path(args.inputs_manifest).read_text())
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if family == "vermeer":
        _run_vermeer(args, device, ckpt_path, records, out_dir)
    else:
        _run_unet(args, device, ckpt_path, esm_from_zip, records, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
