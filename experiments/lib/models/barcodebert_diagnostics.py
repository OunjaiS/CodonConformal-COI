"""Architectural Diagnosis & Embedding Utility for BarcodeBERT on Multi-Length COI Amplicons.

Empirically tests RQ1 from RESEARCH_PLAN.md:
  1. Loads `bioscan-ml/BarcodeBERT` (4-layer, 768-d, non-overlapping 4-mer tokenizer `k=4, stride=4`).
  2. Compares embedding self-consistency (cosine similarity to own 658 bp Folmer barcode) and
     cross-length species retrieval accuracy (`418 bp` BF3/BR2 and `313 bp` Leray -> `658 bp` reference index)
     under:
       - `vanilla_raw`: Standard BarcodeBERT tokenization starting at nucleotide 0 (suffers 4-mer reading-phase
         shift `345 mod 4 = 1` on Leray-313 and 5' positional-embedding shift on both 418 & 313 bp).
       - `folmer_coord_aligned`: Prefix-masked onto canonical Folmer 0..658 coordinate frame (`'N'*240 + seq_418`
         and `'N'*345 + seq_313`), restoring both 4-mer phase and exact positional indices with zero retraining!
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterable
from itertools import product
from pathlib import Path

# Use standard HTTPS CDN downloads rather than Xet CAS reconstruction
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.lib.data.amplicon_slicer import prefix_align_to_folmer_coordinate  # noqa: E402


class BarcodeBertEmbedder:
    """Clean, dependency-minimal wrapper reproducing `bioscan-ml/BarcodeBERT` tokenization & masked mean pooling."""

    def __init__(self, model_id: str = "bioscan-ml/BarcodeBERT", device: str | None = None) -> None:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.k = 4
        self.stride = 4
        self.max_len = 660
        kmers = ["".join(p) for p in product("ACGT", repeat=self.k)]
        vocab = ["[MASK]", "[UNK]"] + kmers
        self.vocab_dict = {tok: idx for idx, tok in enumerate(vocab)}
        self.unk_id = self.vocab_dict["[UNK]"]

        cfg = AutoConfig.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, config=cfg).to(self.device)
        self.model.eval()

    def encode_batch_tokens(self, sequences: Iterable[str]) -> tuple[torch.Tensor, torch.Tensor]:
        all_ids: list[list[int]] = []
        all_masks: list[list[int]] = []
        for s in sequences:
            s = s.upper()[: self.max_len]
            if len(s) < self.max_len:
                s = s + "N" * (self.max_len - len(s))
            tokens = [s[i : i + self.k] for i in range(0, len(s) - self.k + 1, self.stride)]
            ids = [self.vocab_dict.get(t, self.unk_id) for t in tokens]
            mask = [1 if tid != self.unk_id else 0 for tid in ids]
            all_ids.append(ids)
            all_masks.append(mask)
        return (
            torch.tensor(all_ids, dtype=torch.long, device=self.device),
            torch.tensor(all_masks, dtype=torch.long, device=self.device),
        )

    @torch.no_grad()
    def embed(self, sequences: list[str], batch_size: int = 64) -> np.ndarray:
        vecs: list[np.ndarray] = []
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            n_b = len(batch)
            if n_b < batch_size:
                batch = batch + [batch[-1]] * (batch_size - n_b)
            input_ids, attn_mask = self.encode_batch_tokens(batch)
            out = self.model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            # Masked mean pooling over non-[UNK] k-mer tokens (official BarcodeBERT representation)
            mask_f = attn_mask.unsqueeze(-1).float()
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            pooled = (out * mask_f).sum(dim=1) / denom
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            vecs.append(pooled.cpu().numpy()[:n_b])
        if self.device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        return np.vstack(vecs)


def run_amplicon_collapse_diagnosis(parquet_path: Path) -> dict[str, float]:
    df = pd.read_parquet(parquet_path).drop_duplicates(subset=["folmer_658"]).reset_index(drop=True)
    embedder = BarcodeBertEmbedder()

    ref_658 = embedder.embed(df["folmer_658"].tolist())

    raw_418 = embedder.embed(df["bf3_br2_418"].tolist())
    aligned_418 = embedder.embed([prefix_align_to_folmer_coordinate(s, 240) for s in df["bf3_br2_418"]])

    raw_313 = embedder.embed(df["leray_313"].tolist())
    aligned_313 = embedder.embed([prefix_align_to_folmer_coordinate(s, 345) for s in df["leray_313"]])

    def eval_query(q_vecs: np.ndarray) -> tuple[float, float]:
        self_cos = float(np.sum(q_vecs * ref_658, axis=1).mean())
        sims = q_vecs @ ref_658.T
        top1_idx = np.argmax(sims, axis=1)
        exact_top1 = float((top1_idx == np.arange(len(df))).mean())
        return self_cos, exact_top1

    c_r418, acc_r418 = eval_query(raw_418)
    c_a418, acc_a418 = eval_query(aligned_418)
    c_r313, acc_r313 = eval_query(raw_313)
    c_a313, acc_a313 = eval_query(aligned_313)

    metrics = {
        "n_unique_haplotypes": len(df),
        "bf3_418_raw_self_cosine": round(c_r418, 4),
        "bf3_418_aligned_self_cosine": round(c_a418, 4),
        "bf3_418_raw_top1_retrieval": round(acc_r418, 4),
        "bf3_418_aligned_top1_retrieval": round(acc_a418, 4),
        "leray_313_raw_self_cosine": round(c_r313, 4),
        "leray_313_aligned_self_cosine": round(c_a313, 4),
        "leray_313_raw_top1_retrieval": round(acc_r313, 4),
        "leray_313_aligned_top1_retrieval": round(acc_a313, 4),
    }
    print("\n=== BarcodeBERT Short-Amplicon Architectural Diagnosis (Pilot Proof) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    args = parser.parse_args()
    run_amplicon_collapse_diagnosis(args.parquet)


if __name__ == "__main__":
    main()
