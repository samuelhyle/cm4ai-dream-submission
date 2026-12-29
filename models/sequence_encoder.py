"""ESM-2 protein sequence encoder for CM4AI sequence conditioning.

Reuses the established repo pattern: mean-pooled final-layer ESM-2
embeddings, deterministic per-unique-sequence deduplication, MPS/CPU
device selection, and a clear claim boundary (sequence representation
only — no label information).

Model: facebook/esm2_t33_650M_UR50D (650M params, 1280-dim hidden).
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import torch

ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
HIDDEN_SIZE = 1280
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
# ESM-2 vocabulary natively includes IUPAC ambiguity codes (X, B, U, Z, O)
IUPAC_AA = STANDARD_AA | set("XBUZO")
ESM_MAX_SEQ_LEN = 1022  # +2 special tokens = 1024, fits ESM-2 position embeddings (1026)
HEAD_LEN = 722
TAIL_LEN = ESM_MAX_SEQ_LEN - HEAD_LEN  # 300


def sanitize_sequence(sequence: str) -> str:
    """Clean and prepare a raw FASTA sequence for ESM-2.

    - Uppercase, remove whitespace and trailing stop '*'
    - Keep canonical + IUPAC ambiguity codes; map anything else to X
    - For very long proteins (>1022 aa), keep N-terminal 722 aa (signal
      peptides, mitochondrial targeting) + C-terminal 300 aa (KDEL/SKL/CAAX
      localization motifs) joined together so sequence length stays <=1022.
    Never raises on non-canonical residues — proteins must never crash inference.
    """
    seq = "".join(ch for ch in sequence.strip().upper() if not ch.isspace())
    seq = seq.rstrip("*")
    if not seq:
        return "X"
    seq = "".join(ch if ch in IUPAC_AA else "X" for ch in seq)
    if len(seq) > ESM_MAX_SEQ_LEN:
        seq = seq[:HEAD_LEN] + seq[-TAIL_LEN:]
    return seq


class SequenceEncoder:
    """Encodes amino-acid sequences into fixed 1280-dim ESM-2 embeddings.

    Sequences are deduplicated (unique sequences embedded once), mean-pooled
    over the final layer, and cached in memory. A report dictionary is kept
    for provenance.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        batch_size: int = 8,
        model_name: str = ESM_MODEL,
    ):
        from transformers import AutoModel, AutoTokenizer

        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.batch_size = batch_size
        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval().to(device)
        self.hidden_size = self.model.config.hidden_size
        self._cache: dict[str, np.ndarray] = {}
        self._report = {
            "model": model_name,
            "device": device,
            "hidden_size": self.hidden_size,
            "unique_sequences": 0,
            "total_calls": 0,
        }

    @staticmethod
    def _validate_sequence(seq: str) -> str:
        return sanitize_sequence(seq)

    @torch.no_grad()
    def _embed(self, sequences: list[str]) -> np.ndarray:
        out = np.zeros((len(sequences), self.hidden_size), dtype=np.float32)
        for start in range(0, len(sequences), self.batch_size):
            chunk = sequences[start : start + self.batch_size]
            chunk_clean = [sanitize_sequence(s) for s in chunk]
            encoded = self.tokenizer(
                chunk_clean,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=ESM_MAX_SEQ_LEN + 2,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            result = self.model(**encoded)
            hidden = result.last_hidden_state  # (batch, seq_len+2, hidden)
            attention = (
                encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            )
            pooled = (hidden * attention).sum(dim=1) / attention.sum(
                dim=1
            ).clamp(min=1)
            out[start : start + len(chunk)] = pooled.detach().cpu().numpy()
        return out

    def encode(self, sequence: str) -> np.ndarray:
        """Return the 1280-dim embedding for one sequence."""
        self._report["total_calls"] += 1
        seq = self._validate_sequence(sequence)
        if seq in self._cache:
            return self._cache[seq]
        embedding = self._embed([seq])[0]
        self._cache[seq] = embedding
        self._report["unique_sequences"] = len(self._cache)
        return embedding

    def encode_many(self, sequences: list[str]) -> np.ndarray:
        """Embed many sequences, reusing the cache for duplicates."""
        seqs = [self._validate_sequence(s) for s in sequences]
        missing = [s for s in seqs if s not in self._cache]
        if missing:
            embedded = self._embed(missing)
            for seq, emb in zip(missing, embedded):
                self._cache[seq] = emb
        out = np.stack([self._cache[s] for s in seqs])
        self._report["unique_sequences"] = len(self._cache)
        return out

    def report(self) -> dict:
        return dict(self._report)

    def save_cache(self, path: str | Path) -> None:
        """Persist the embedding cache as an NPZ for reuse across runs."""
        if not self._cache:
            return
        keys = list(self._cache.keys())
        values = np.stack([self._cache[k] for k in keys])
        np.savez_compressed(
            path,
            sequences=np.array(keys, dtype=object),
            embeddings=values.astype(np.float32),
        )

    def load_cache(self, path: str | Path) -> None:
        """Load a previously saved embedding cache."""
        data = np.load(path, allow_pickle=True)
        keys = data["sequences"].tolist()
        values = data["embeddings"]
        self._cache = {k: v for k, v in zip(keys, values)}
        self._report["unique_sequences"] = len(self._cache)


@lru_cache(maxsize=1)
def get_encoder(device: Optional[str] = None) -> SequenceEncoder:
    """Singleton encoder (useful inside the prediction container)."""
    return SequenceEncoder(device=device)
