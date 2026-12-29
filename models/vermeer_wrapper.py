"""Clean wrapper around Microsoft's Vermeer (channel-adaptive autoregressive model).

Used for BOTH fine-tuning and challenge-format inference (not imported by our
from-scratch UNet model).

Repo: https://github.com/microsoft/vermeer (pinned commit via Modal image).
Pretrained checkpoints: microsoft/vermeer-L-AP (attention-pooled per-residue
ESMC-600M embeddings) or microsoft/vermeer-L (mean-pooled ESM-C).

Channel order follows Vermeer's convention AND our dataset's convention:
  [nucleus (0), microtubules (1), er (2), protein (3)].
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn

VOCAB_SIZE = 16384
CODEBOOK_SIZE = 16384
CODEBOOK_EMBED_DIM = 8
BLOCK_SIZE = 256  # 16x16 patches per channel at 256x256
TOKENS_PER_CHANNEL = BLOCK_SIZE + 2  # 258 (SOC + 256 + EOC)
N_CHANNELS = 4
LATENT_SIZE = 16


def setup_vermeer_path(repo_root: str | Path = "/opt/vermeer") -> None:
    p = str(Path(repo_root) / "vermeer")
    if p not in sys.path:
        sys.path.insert(0, p)


class VermeerEngine:
    def __init__(
        self,
        ckpt_path: str | Path,
        vq_ckpt_path: str | Path,
        model_type: str = "ca_esm_embed_full",
        esm_dim: int = 1152,
        device: str = "cuda",
        repo_root: str | Path = "/opt/vermeer",
        train_mode: bool = False,
    ):
        setup_vermeer_path(repo_root)
        from tokenizer.tokenizer_image.vq_model import VQ_models
        from autoregressive.models.gpt_ca import GPT_models

        self.device = device
        self.model_type = model_type
        self.esm_dim = esm_dim

        # VQ-VAE
        self.vq_model = VQ_models["VQ-16"](
            codebook_size=CODEBOOK_SIZE,
            codebook_embed_dim=CODEBOOK_EMBED_DIM,
        ).to(device).eval()
        vq_ckpt = torch.load(vq_ckpt_path, map_location="cpu", weights_only=False)
        vq_sd = vq_ckpt["model"] if "model" in vq_ckpt else vq_ckpt
        self.vq_model.load_state_dict(vq_sd)
        for p in self.vq_model.parameters():
            p.requires_grad_(False)

        # GPT-CA
        self.gpt = GPT_models["GPT-L"](
            vocab_size=VOCAB_SIZE,
            n_max_channels=4,
            block_size_per_channel=BLOCK_SIZE,
            model_type=model_type,
            esm_dim=esm_dim,
            cls_token_num=1,
        ).to(device=device, dtype=torch.bfloat16)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model" in ckpt:
            sd = ckpt["model"]
        elif "module" in ckpt:
            sd = ckpt["module"]
        elif "state_dict" in ckpt:
            sd = ckpt["state_dict"]
        else:
            sd = ckpt
        # Handle DDP "module." prefix
        sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
        res = self.gpt.load_state_dict(sd, strict=False)
        print(f"Vermeer loaded. missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
        if len(res.missing_keys) > 0:
            print("  first missing:", res.missing_keys[:5])
        if len(res.unexpected_keys) > 0:
            print("  first unexpected:", res.unexpected_keys[:5])

        if train_mode:
            self.gpt.train()
        else:
            self.gpt.eval()
        for p in self.vq_model.parameters():
            p.requires_grad_(False)

    # ---- VQ encoding / token assembly ----

    @torch.no_grad()
    def encode_vq(self, imgs01: torch.Tensor, batch: int = 32) -> torch.Tensor:
        """Encode float images in [0, 1], shape (B, C, H, W), to VQ codes (B, C, 256)."""
        n, c = imgs01.shape[0], imgs01.shape[1]
        flat = imgs01.reshape(n * c, 1, imgs01.shape[-2], imgs01.shape[-1]).clamp(0.0, 1.0)
        # Exact uint8 quantization as in Vermeer's extract_codes_ca.py (PIL uint8 -> ToTensor -> [-1,1])
        flat_u8 = (flat * 255.0).round().byte().float() / 255.0
        out = []
        self.vq_model.eval()
        for s in range(0, flat_u8.shape[0], batch):
            x = flat_u8[s : s + batch].to(self.device)
            x3 = x.repeat(1, 3, 1, 1) * 2.0 - 1.0
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
                _, _, [_, _, idx] = self.vq_model.encode(x3)
            out.append(idx.reshape(x.shape[0], -1).long().cpu())
        codes = torch.cat(out, dim=0).reshape(n, c, -1)
        return codes

    @staticmethod
    def build_channel_blocks(codes: torch.Tensor) -> torch.Tensor:
        """codes (B, 4, 256) -> full sequence (B, 1032) with SOC_i = 16384+i, EOC_i = 16388+i."""
        b = codes.shape[0]
        blocks = []
        for ch in range(4):
            soc = torch.full((b, 1), VOCAB_SIZE + ch, dtype=torch.long, device=codes.device)
            eoc = torch.full((b, 1), VOCAB_SIZE + 4 + ch, dtype=torch.long, device=codes.device)
            blocks.append(torch.cat([soc, codes[:, ch].long(), eoc], dim=1))
        return torch.cat(blocks, dim=1)

    @staticmethod
    def build_prefix_from_refs(ref_codes: torch.Tensor) -> torch.Tensor:
        """ref_codes (B, 3, 256) -> prefix tokens (B, 774) for channels 0, 1, 2."""
        b = ref_codes.shape[0]
        blocks = []
        for ch in range(3):
            soc = torch.full((b, 1), VOCAB_SIZE + ch, dtype=torch.long, device=ref_codes.device)
            eoc = torch.full((b, 1), VOCAB_SIZE + 4 + ch, dtype=torch.long, device=ref_codes.device)
            blocks.append(torch.cat([soc, ref_codes[:, ch].long(), eoc], dim=1))
        return torch.cat(blocks, dim=1)

    @torch.no_grad()
    def decode_protein_from_tokens(self, full_seq: torch.Tensor) -> torch.Tensor:
        """Decode full sequence (B, 1032) -> protein image in [0, 1], shape (B, 256, 256)."""
        setup_vermeer_path()
        from autoregressive.models.generate_ca import decode_tokens_to_images

        imgs = decode_tokens_to_images(
            full_seq.long().to(self.device), self.vq_model, N_CHANNELS, TOKENS_PER_CHANNEL,
            LATENT_SIZE, CODEBOOK_EMBED_DIM,
        )  # (B, 4, 3, 256, 256) in [-1, 1]
        # Protein channel index 3; average replicated RGB channels; map [-1,1] -> [0,1]
        prot = imgs[:, 3].mean(dim=1)
        return ((prot + 1.0) * 0.5).clamp(0.0, 1.0)

    # ---- ESM-C sequence conditioning ----

    @staticmethod
    def pad_esm_embeddings(embs: list[np.ndarray], dtype=torch.float32, device="cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pad list of (L_i, D) embeddings -> cond (B, Lmax, D), non_mask (B, Lmax) True=valid, lens (B,)."""
        b = len(embs)
        lens = torch.tensor([e.shape[0] for e in embs], dtype=torch.long)
        lmax = int(lens.max().item())
        dim = embs[0].shape[-1]
        cond = torch.zeros((b, lmax, dim), dtype=dtype)
        non_mask = torch.zeros((b, lmax), dtype=torch.bool)
        for i, e in enumerate(embs):
            li = e.shape[0]
            cond[i, :li] = torch.from_numpy(e.astype(np.float32))
            non_mask[i, :li] = True
        return cond.to(device), non_mask.to(device), lens.to(device)

    @torch.no_grad()
    def _generate_with_prefix_cfg_safe(
        self,
        cond: torch.Tensor,
        prefix_tokens: torch.Tensor,
        non_mask: torch.Tensor,
        lens: torch.Tensor,
        cfg_scale: float = 1.0,
        temperature: float = 1.0,
        top_k: int = 2000,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """CFG-safe generate loop (fixes Vermeer's undoubled padding_mask/lens bug).

        Upstream generate_with_prefix doubles cond_idx and prefix_tokens for
        cfg_scale > 1 but passes undoubled padding_mask and lens to prefill,
        causing IndexError in batched PLMAttentionHead. Here we build cond_combined
        and prefix_combined ourselves and pass matching doubled non_mask/lens.
        """
        setup_vermeer_path()
        from autoregressive.models.generate_ca import decode_n_tokens

        model = self.gpt
        b = cond.shape[0]
        dev = self.device
        tokens_per_channel = TOKENS_PER_CHANNEL
        n_total_channels = 4
        prefix_len = prefix_tokens.shape[1]
        total_tokens = n_total_channels * tokens_per_channel + 1
        num_new_tokens = total_tokens - prefix_len

        if cfg_scale > 1.0:
            if not hasattr(model.cls_embedding, "uncond_embedding"):
                raise ValueError("CFG requires cls_embedding.uncond_embedding")
            null_vec = model.cls_embedding.uncond_embedding.view(1, 1, -1).to(
                dtype=cond.dtype, device=cond.device
            )
            cond_null = torch.zeros_like(cond) + null_vec
            cond_combined = torch.cat([cond, cond_null], dim=0)
            prefix_combined = torch.cat([prefix_tokens, prefix_tokens], dim=0)
            non_mask_c = torch.cat([non_mask, non_mask], dim=0)
            lens_c = torch.cat([lens, lens], dim=0)
        else:
            cond_combined = cond
            prefix_combined = prefix_tokens
            non_mask_c = non_mask
            lens_c = lens

        max_seq_length = 1 + total_tokens
        with torch.device(dev):
            model.setup_caches(
                max_batch_size=(b * 2 if cfg_scale > 1.0 else b),
                max_seq_length=max_seq_length,
                dtype=model.tok_embeddings_extended.weight.dtype,
            )

        seq = torch.empty((b, total_tokens), dtype=torch.long, device=dev)
        seq[:, :prefix_len] = prefix_tokens

        input_pos_cond_prefix = torch.arange(0, 1 + prefix_len, device=dev, dtype=torch.int)
        logits, _ = model(
            prefix_combined, cond_idx=cond_combined, input_pos=input_pos_cond_prefix,
            non_mask=non_mask_c, lens=lens_c,
        )
        from autoregressive.models.generate_ca import sample as sample_logits

        last_logits = logits[:, -1, :]
        if cfg_scale > 1.0:
            cond_logits, uncond_logits = torch.split(last_logits, b, dim=0)
            last_logits = uncond_logits + (cond_logits - uncond_logits) * cfg_scale
        # Sample first token directly via helper (expects logits over last position)
        first_tok = sample_logits(
            last_logits.unsqueeze(1), temperature=temperature, top_k=top_k, top_p=top_p, sample_logits=True
        )[0]
        seq[:, prefix_len : prefix_len + 1] = first_tok

        if num_new_tokens > 1:
            input_pos = torch.tensor([prefix_len + 1], device=dev, dtype=torch.int)
            gen_tokens, _ = decode_n_tokens(
                model, first_tok, input_pos, num_new_tokens - 1,
                cfg_scale=cfg_scale, cfg_interval=-1,
                padding_mask=None, lens=None,
                temperature=temperature, top_k=top_k, top_p=top_p, sample_logits=True,
            )
            seq[:, prefix_len + 1 :] = torch.cat(gen_tokens, dim=1)

        return seq

    @torch.no_grad()
    def generate_protein(
        self,
        ref_images01: torch.Tensor,  # (B, 3, 256, 256) in [0, 1], order [nuc, mt, er]
        esm_list: list[np.ndarray],  # list of (L_i, esm_dim) arrays
        temperature: float = 1.0,
        top_k: int = 2000,
        top_p: float = 1.0,
        cfg_scale: float = 1.0,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Generate protein channel at 256x256 in [0, 1], shape (B, 256, 256)."""
        setup_vermeer_path()
        from autoregressive.models.generate_ca import generate_with_prefix

        self.gpt.eval()
        if seed is not None:
            torch.manual_seed(seed)

        ref_codes = self.encode_vq(ref_images01).to(self.device)  # (B, 3, 256)
        prefix_tokens = self.build_prefix_from_refs(ref_codes).to(self.device)  # (B, 774)
        cond, non_mask, lens = self.pad_esm_embeddings(
            esm_list, dtype=torch.bfloat16, device=self.device
        )

        generated = self._generate_with_prefix_cfg_safe(
            cond=cond,
            prefix_tokens=prefix_tokens,
            non_mask=non_mask,
            lens=lens,
            cfg_scale=cfg_scale,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )  # (B, 1033) — includes trailing EOS

        # Trim trailing EOS to get 1032 = 4 * 258
        expected = N_CHANNELS * TOKENS_PER_CHANNEL
        if generated.shape[1] > expected:
            generated = generated[:, :expected]
        elif generated.shape[1] < expected:
            pad_n = expected - generated.shape[1]
            generated = torch.cat([generated, torch.zeros((generated.shape[0], pad_n), dtype=generated.dtype, device=self.device)], dim=1)

        return self.decode_protein_from_tokens(generated)
