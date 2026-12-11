"""Tree-Free Cryptic Nuclear NUMT & PCR Chimera Anomaly Gate (Stage 1 OOD Authentication).

Addresses RQ3 in RESEARCH_PLAN.md:
Separates true unseen tropical mitochondrial COI amplicons (which evolve under strong purifying
selection on COX1 catalytic/transmembrane structure and have taxonomically coherent 5' and 3' halves)
from two major metabarcoding artefacts that pass naive length checks:
  1. `obvious_numt`: Caught deterministically by Table-5 internal stop codons or reading-frame breakdown.
  2. `cryptic_numt` (intact Table-5 ORF, 0 stop codons): Caught via:
       - Elevated nonsynonymous (1st + 2nd codon position) substitution fraction `(d12 / d_total)`
         relative to nearest mitochondrial neighbor (neutral nuclear drift vs. mitochondrial purifying selection!).
       - Amino-acid deviation across highly conserved Coleoptera Folmer COX1 motif sites.
       - Local contrastive embedding outlier distance.
  3. `pcr_chimera`: Caught via **Split-Half 5' vs. 3' Embedding & Taxonomic Discordance**
     (5' half and 3' half retrieve divergent genera/subfamilies in FAISS!).

Calibrated via Split-Conformal OOD Quantile on held-out calibration species so >= 95-99% of true
unseen biological species pass Stage 1 without false rejection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.lib.data.amplicon_slicer import TRIBOLIUM_FOLMER_219AA, translate_table5_safe


def _exact_topk(ref_vecs: np.ndarray, qry_vecs: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, len(ref_vecs))
    sim_mat = qry_vecs.astype(np.float32) @ ref_vecs.astype(np.float32).T
    part = np.argpartition(-sim_mat, kth=k - 1, axis=1)[:, :k]
    part_sims = np.take_along_axis(sim_mat, part, axis=1)
    order = np.argsort(-part_sims, axis=1)
    return np.take_along_axis(part_sims, order, axis=1), np.take_along_axis(part, order, axis=1)


# Highly conserved catalytic/structural residue positions in the 219-aa Folmer COI-5P protein
CONSERVED_AA_INDICES = [
    2, 3, 5, 6, 8, 9, 10, 20, 24, 29, 30, 31, 39, 41, 42, 54, 60, 61, 63, 71, 72,
    73, 75, 76, 83, 84, 86, 102, 103, 106, 107, 108, 109, 111, 112, 119, 129, 130,
    132, 146, 165, 166, 189, 192, 205, 207, 208, 209, 211, 214,
]


def best_frame_codon_diagnostics(seq: str, template_offset_aa: int, expected_frame: int) -> dict[str, float]:
    """Computes Table-5 stop codons and conserved amino-acid mismatch rate for an amplicon window."""
    prot_exp, stops_exp = translate_table5_safe(seq, frame=expected_frame)
    min_stops = min(translate_table5_safe(seq, frame=f)[1] for f in (0, 1, 2))

    # Compare overlapping conserved residue sites against TRIBOLIUM_FOLMER_219AA
    conserved_checked = 0
    conserved_mismatches = 0
    for idx_in_prot, aa in enumerate(prot_exp):
        folmer_aa_pos = template_offset_aa + idx_in_prot
        if folmer_aa_pos in CONSERVED_AA_INDICES and folmer_aa_pos < len(TRIBOLIUM_FOLMER_219AA) and aa != "X":
            conserved_checked += 1
            if aa != TRIBOLIUM_FOLMER_219AA[folmer_aa_pos]:
                conserved_mismatches += 1

    cons_mismatch_rate = conserved_mismatches / max(1, conserved_checked)
    return {
        "min_stops_any_frame": float(min_stops),
        "expected_frame_stops": float(stops_exp),
        "conserved_aa_mismatch_rate": float(cons_mismatch_rate),
    }


def codon_position_d12_ratio(query_seq: str, nearest_ref_seq: str, expected_frame: int) -> float:
    """Fraction of nucleotide substitutions occurring at 1st or 2nd codon positions (`d12 / d_total`).

    In functional Coleoptera mtDNA COI, purifying selection confines ~80-92% of substitutions to 3rd
    codon positions (`d12_ratio` ~ 0.08 - 0.22). In nuclear pseudogenes (cryptic NUMTs), neutral nuclear
    mutations hit 1st, 2nd, and 3rd positions at ~equal 2/3 rates (`d12_ratio` -> 0.35 - 0.70)!
    """
    L = min(len(query_seq), len(nearest_ref_seq))
    d12 = 0
    d_tot = 0
    for i in range(L):
        a, b = query_seq[i], nearest_ref_seq[i]
        if a in "ACGT" and b in "ACGT" and a != b:
            d_tot += 1
            codon_pos = ((i - expected_frame) % 3)  # 0=1st, 1=2nd, 2=3rd codon position
            if codon_pos in (0, 1):
                d12 += 1
    if d_tot < 3:
        return 0.10
    return float(d12 / d_tot)


def extract_numt_chimera_features(
    query_seqs: list[str],
    ref_seqs_same_window: list[str],
    ref_genera: np.ndarray,
    full_embed_fn,
    amplicon_name: str = "leray_313",
) -> pd.DataFrame:
    """Computes the 5 interpretable Stage-1 authentication features for each query amplicon."""
    # Determine expected codon reading frame & amino-acid start offset in Folmer 219-aa template:
    # Folmer_658: codon 0 starts at index 1 -> frame=1, aa_offset=0
    # BF3_418 (starts at Folmer 240): (240 - 1) = 239 = 79*3 + 2 -> next codon 80 starts at index 1 -> frame=1, aa_offset=80
    # Leray_313 (starts at Folmer 345): (345 - 1) = 344 = 114*3 + 2 -> next codon 115 starts at index 1 -> frame=1, aa_offset=115
    aa_offset_map = {"folmer_658": 0, "bf3_br2_418": 80, "leray_313": 115}
    aa_offset = aa_offset_map.get(amplicon_name, 0)
    expected_frame = 1

    ref_vecs = full_embed_fn(ref_seqs_same_window)
    qry_vecs = full_embed_fn(query_seqs)

    sims, nbrs = _exact_topk(ref_vecs, qry_vecs, k=5)

    # Split-half 5' and 3' sub-embeddings to expose PCR chimeras
    ref_5p = [s[: len(s) // 2] for s in ref_seqs_same_window]
    ref_3p = [s[len(s) // 2 :] for s in ref_seqs_same_window]
    qry_5p = [s[: len(s) // 2] for s in query_seqs]
    qry_3p = [s[len(s) // 2 :] for s in query_seqs]

    r5_vecs = full_embed_fn(ref_5p)
    r3_vecs = full_embed_fn(ref_3p)
    q5_vecs = full_embed_fn(qry_5p)
    q3_vecs = full_embed_fn(qry_3p)

    s5, n5 = _exact_topk(r5_vecs, q5_vecs, k=1)
    s3, n3 = _exact_topk(r3_vecs, q3_vecs, k=1)

    rows = []
    for i, qseq in enumerate(query_seqs):
        nearest_idx = int(nbrs[i, 0])
        top1_cos = float(sims[i, 0])
        codon_info = best_frame_codon_diagnostics(qseq, aa_offset, expected_frame)
        d12_rat = codon_position_d12_ratio(qseq, ref_seqs_same_window[nearest_idx], expected_frame)

        # Split-half discordance: cosine between full-reference vectors of 5'-best match vs 3'-best match!
        idx_best_5 = int(n5[i, 0])
        idx_best_3 = int(n3[i, 0])
        half_ref_accordance = float(np.dot(ref_vecs[idx_best_5], ref_vecs[idx_best_3]))
        split_half_discordance = max(0.0, 1.0 - half_ref_accordance)
        genus_mismatch = float(ref_genera[idx_best_5] != ref_genera[idx_best_3])

        rows.append(
            {
                "min_stops_any_frame": codon_info["min_stops_any_frame"],
                "expected_frame_stops": codon_info["expected_frame_stops"],
                "conserved_aa_mismatch_rate": codon_info["conserved_aa_mismatch_rate"],
                "d12_nonsyn_proxy_ratio": d12_rat,
                "embedding_novelty_dist": max(0.0, 1.0 - top1_cos),
                "split_half_discordance": split_half_discordance,
                "split_half_genus_disagree": genus_mismatch,
            }
        )
    return pd.DataFrame(rows)
