"""Codon-position similarity, candidate shortlisting and singleton-safe margin features (Section 2.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

RANKS = ("family", "genus", "species")

#: Candidates kept per query, ranked by the pooled similarity below.
SHORTLIST_SIZE = 25
#: Pooled similarity used for shortlisting: weights of (s_all, s_12, s_AA).
SHORTLIST_WEIGHTS = (0.50, 0.25, 0.25)
#: Rank-specific affinity weights of (s_all, s_12, s_AA) (manuscript Eq. 5).
AFFINITY_WEIGHTS = {
    "species": (0.86, 0.06, 0.08),
    "genus": (0.42, 0.26, 0.32),
    "family": (0.25, 0.35, 0.40),
}
FEATURE_NAMES = ("s_all", "s_12", "s_3", "s_aa", "margin_s_all", "margin_affinity")
_BLOCK = 512


def _onehot(mat: np.ndarray, alphabet: str) -> tuple[np.ndarray, np.ndarray]:
    """(N, L) ASCII matrix -> (N, L*C) float32 one-hot and (N, 1) count of valid positions (>= 1)."""
    n, length = mat.shape
    out = np.zeros((n, length, len(alphabet)), dtype=np.float32)
    for k, ch in enumerate(alphabet):
        out[:, :, k] = mat == ord(ch)
    valid = np.maximum(out.sum(axis=(1, 2), keepdims=False)[:, None], 1.0).astype(np.float32)
    return out.reshape(n, length * len(alphabet)), valid


def similarity_matrices(
    ref_nt: np.ndarray, ref_aa: np.ndarray, q_nt: np.ndarray, q_aa: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gap-free identities over the query's valid positions: overall, codon positions 1+2, position 3, amino acid."""
    pos12 = np.ones(ref_nt.shape[1], dtype=bool)
    pos12[0::3] = False  # Folmer position 0 is codon position 3 (frame 1)
    pos3 = ~pos12

    def ident(r: np.ndarray, q: np.ndarray, alphabet: str) -> np.ndarray:
        r_oh, _ = _onehot(r, alphabet)
        q_oh, q_den = _onehot(q, alphabet)
        return (q_oh @ r_oh.T) / q_den

    s_all = ident(ref_nt, q_nt, "ACGT")
    s_12 = ident(ref_nt[:, pos12], q_nt[:, pos12], "ACGT")
    s_3 = ident(ref_nt[:, pos3], q_nt[:, pos3], "ACGT")
    s_aa = ident(ref_aa, q_aa, "ACDEFGHIKLMNPQRSTVWY*")
    return s_all, s_12, s_3, s_aa


def rank_candidates_and_features(
    ref_df: pd.DataFrame,
    ref_nt: np.ndarray,
    ref_aa: np.ndarray,
    q_nt: np.ndarray,
    q_aa: np.ndarray,
    shortlist_size: int = SHORTLIST_SIZE,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    """Top candidate label and six features per query and rank.

    For each query, the ``shortlist_size`` references with the highest pooled similarity are kept.
    Within that shortlist, candidates are ordered by the rank-specific affinity; the top candidate's
    label is the prediction, and the features are its s_all, s_12, s_3 and s_AA plus two margins
    against the highest-affinity shortlisted candidate of a different taxon (or against the lowest
    shortlisted candidate when every shortlisted candidate shares the label).
    """
    n_q = len(q_nt)
    k_eff = min(shortlist_size, len(ref_df))
    labels = {r: ref_df[r].to_numpy() for r in RANKS}
    preds: dict[str, list[str]] = {r: [] for r in RANKS}
    feats: dict[str, np.ndarray] = {r: np.zeros((n_q, len(FEATURE_NAMES)), dtype=np.float64) for r in RANKS}

    s_all_full, s_12_full, s_3_full, s_aa_full = similarity_matrices(ref_nt, ref_aa, q_nt, q_aa)
    w_all, w_12, w_aa = SHORTLIST_WEIGHTS

    for start in range(0, n_q, _BLOCK):
        end = min(start + _BLOCK, n_q)
        s_all, s_12, s_3, s_aa = (m[start:end] for m in (s_all_full, s_12_full, s_3_full, s_aa_full))
        pool = w_all * s_all + w_12 * s_12 + w_aa * s_aa
        shortlist = np.argpartition(-pool, kth=k_eff - 1, axis=1)[:, :k_eff]

        for bi in range(end - start):
            qi = start + bi
            c_idx = shortlist[bi]
            c_all, c_12, c_3, c_aa = s_all[bi, c_idx], s_12[bi, c_idx], s_3[bi, c_idx], s_aa[bi, c_idx]

            for r in RANKS:
                a_all, a_12, a_aa = AFFINITY_WEIGHTS[r]
                aff = a_all * c_all + a_12 * c_12 + a_aa * c_aa
                order = np.argsort(-aff)
                o_all, o_12, o_3, o_aa, o_aff = c_all[order], c_12[order], c_3[order], c_aa[order], aff[order]
                lbls = labels[r][c_idx[order]]
                best = str(lbls[0])
                same = lbls == best
                diff_all = o_all[~same]
                diff_aff = o_aff[~same]
                margin_all = float(o_all[0] - (diff_all[0] if len(diff_all) else o_all[-1]))
                margin_aff = float(o_aff[0] - (diff_aff[0] if len(diff_aff) else o_aff[-1]))

                preds[r].append(best)
                feats[r][qi] = [float(o_all[0]), float(o_12[0]), float(o_3[0]), float(o_aa[0]), margin_all, margin_aff]

    return preds, feats
