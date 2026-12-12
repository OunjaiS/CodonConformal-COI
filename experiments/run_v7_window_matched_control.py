"""
V7 Window-Matched Reference Control for Pretrained BarcodeBERT (Protocol A, closed-set species recall).

Separates two explanations for the collapse of raw (unanchored) BarcodeBERT on internal fragments:
  (a) 5' positional / 4-mer phase displacement of query tokens relative to full-length references, versus
  (b) fragment-reference content/length mismatch (full 658 bp references vs. 418/313 bp queries).

Condition 1 (as in Table 2): query window vs. full-length Folmer-658 reference embeddings.
Condition 2 (control):      query window vs. reference haplotypes trimmed to the SAME window (identical
                            token positions and content span for query and reference).

Same model (bioscan-ml/BarcodeBERT), tokenizer, masked mean pooling, cosine top-1, 8-core CPU, test split.
Saves `outputs/tables/V7_WindowMatched_BarcodeBERT_Control.csv`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.lib.evaluation.conformal_hierarchy import compute_rank_metrics  # noqa: E402
from experiments.lib.models.barcodebert_diagnostics import BarcodeBertEmbedder  # noqa: E402

RANKS = ("family", "genus", "species")


def main() -> None:
    torch.set_num_threads(8)
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    tst_a = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)
    ref_taxa = {r: set(ref_a[r]) for r in RANKS}
    tst_in = {r: tst_a[r].isin(ref_taxa[r]).to_numpy() for r in RANKS}

    emb = BarcodeBertEmbedder(device="cpu")
    ref_full = emb.embed(ref_a["folmer_658"].tolist(), batch_size=256)

    rows = []
    for win in ("folmer_658", "bf3_br2_418", "leray_313"):
        q = emb.embed(tst_a[win].tolist(), batch_size=256)
        ref_win = ref_full if win == "folmer_658" else emb.embed(ref_a[win].tolist(), batch_size=256)
        for cond, ref_e in (("full_length_reference", ref_full), ("window_matched_reference", ref_win)):
            idx = np.argmax(q @ ref_e.T, axis=1)
            for r in RANKS:
                m = compute_rank_metrics(ref_a[r].to_numpy()[idx], tst_a[r].to_numpy(), tst_in[r])
                rows.append({"window": win, "reference_condition": cond, "rank": r,
                             "closed_set_recall": round(float(m["closed_set_recall"]), 4)})
                print(f"[{win:11s} | {cond:24s} | {r:7s}] closed-set recall = {m['closed_set_recall']*100:.1f}%", flush=True)

    out = ROOT / "outputs/tables/V7_WindowMatched_BarcodeBERT_Control.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
