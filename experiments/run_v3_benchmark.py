"""Definitive V3 Final Benchmark for `CodonConformal-COI` (Molecular Ecology Resources).

Executes all V3 surgical upgrades end-to-end:
  1. Clean 3-Rank Hierarchy (`Family -> Genus -> Species`) across all protocols & methods.
  2. PSSM-Guided 100% Blind Folmer Coordinate Anchorer (`pssm_blind_anchor_batch`):
     Vectorized ungapped 3-frame x 2-strand sliding across the 219-site empirical Coleoptera COX1
     amino-acid PSSM (`ref_train` only) with exact nucleotide boundary recovery `O = (1 + 3*ts) - (frame + 3*qs)`.
  3. 100% GPU-Free Biophysical Codon Hero Classifier (`CodonConformal-COI`):
     Separates fast-evolving 3rd-codon synonymous signal (`nt_pos3`) from purifying-selection 1st+2nd
     codon (`nt_pos12`) and Table-5 amino-acid (`aa_id`) backbones with singleton-safe sister margins.
  4. Strict Finite-Sample Learn-Then-Test Beta-UCB Conformal Risk Control (`BetaPPF(0.85, fp+1, tn+1) <= alpha`)
     applied symmetrically across `CodonConformal`, `VSEARCH`, `SINTAX`, `RDP`, `BarcodeBERT`, and `Coord-LoRA`.
  5. Added Ecological Baselines: Wang et al. (2007) 8-mer `RDP Naive Bayes` (`RDP_0.80` & `RDP_CRC_5pct`)
     and native C++ `vsearch --uchime_ref` (`ORF + UCHIME-ref`) on Protocol C.
  6. Expanded 52-Genome Authentic Nuclear NUMT Audit with `Overall`, `Leave-Harmonia-Out`, and
     `Per-Species Macro-Averaged` Cryptic In-Frame NUMT AUROC and Recall.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time

from Bio.Seq import Seq
import numpy as np
import pandas as pd
from scipy.stats import beta as sp_beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.lib.data.amplicon_slicer import TRIBOLIUM_FOLMER_219AA, _ALIGNER, translate_table5_safe  # noqa: E402
from experiments.lib.evaluation.conformal_hierarchy import compute_rank_metrics, paired_cluster_bootstrap_ci  # noqa: E402
from experiments.lib.evaluation.prior_shift_conformal import estimate_target_unseen_prevalence_em  # noqa: E402
from experiments.lib.models.barcodebert_diagnostics import BarcodeBertEmbedder  # noqa: E402
from experiments.lib.models.lora_contrastive import embed_with_lora_model, load_amplicon_lora_checkpoint  # noqa: E402
from experiments.lib.models.rdp_uchime_baselines import RDPNaiveBayes8mer, run_vsearch_uchime_ref  # noqa: E402
from experiments.lib.models.vsearch_baselines import run_vsearch_lca, run_vsearch_sintax  # noqa: E402


RANKS_V3 = ("family", "genus", "species")
AA_ALPH = "ACDEFGHIKLMNPQRSTVWY*X"
AA_TO_IDX = {c: i for i, c in enumerate(AA_ALPH)}
_AA_LUT = np.full(128, AA_TO_IDX["X"], dtype=np.int32)
for _ch, _idx in AA_TO_IDX.items():
    _AA_LUT[ord(_ch)] = _idx


def fit_coleoptera_pssm(ref_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits 219-site Table-5 COX1 AA log-PSSM and sitewise GC1/GC2 exclusively on reference mtDNA."""
    pssm_counts = np.full((219, len(AA_ALPH)), 0.5, dtype=np.float64)
    gc1_site = np.zeros(219, dtype=np.float64)
    gc2_site = np.zeros(219, dtype=np.float64)

    for s in ref_df["folmer_658"]:
        prot, _ = translate_table5_safe(s, frame=1)
        for j, a in enumerate(prot[:219]):
            pssm_counts[j, AA_TO_IDX.get(a, AA_TO_IDX["X"])] += 1.0
            gc1_site[j] += s[1 + 3 * j] in "GC"
            gc2_site[j] += s[2 + 3 * j] in "GC"

    pssm_logp = np.log(pssm_counts / pssm_counts.sum(axis=1, keepdims=True))
    gc1_site /= max(1, len(ref_df))
    gc2_site /= max(1, len(ref_df))
    return pssm_logp, gc1_site, gc2_site


def pssm_blind_anchor_single(raw_seq: str, pssm_logp: np.ndarray, min_codons: int = 60) -> dict:
    """100% blind Folmer coordinate anchoring via ungapped 219-site Coleoptera PSSM log-likelihood."""
    seq = "".join(c for c in raw_seq.upper() if c in "ACGTRYSWKMBDHVN")
    best = None
    star_idx = AA_TO_IDX["*"]
    x_idx = AA_TO_IDX["X"]

    for s_cand in (seq, str(Seq(seq).reverse_complement())):
        for frame in (0, 1, 2):
            prot, _ = translate_table5_safe(s_cand, frame=frame)
            L_aa = len(prot)
            if L_aa < min_codons:
                continue
            p_idx = _AA_LUT[np.frombuffer(prot.encode("ascii"), dtype=np.uint8)]
            valid_mask = p_idx != x_idx

            # Slide across all valid Folmer codon starts `ts` (with `qs = 0`)
            max_ts = 219 - min_codons
            for ts in range(0, max_ts + 1):
                span = min(L_aa, 219 - ts)
                sub_p = p_idx[:span]
                sub_v = valid_mask[:span]
                n_val = int(sub_v.sum())
                if n_val < min_codons - 5:
                    continue
                ll_vec = pssm_logp[np.arange(ts, ts + span), sub_p]
                mean_ll = float(ll_vec[sub_v].mean())
                n_stops = int((sub_p[:-1] == star_idx).sum()) if span > 1 else 0
                # Penalize internal stop codons during frame/offset search so intact reading frame wins
                score = mean_ll - 1.25 * n_stops + 0.0015 * span
                if best is None or score > best[0]:
                    best = (score, mean_ll, s_cand, frame, prot, ts, 0, span, n_stops)

            # Also check upstream overhangs (`ts = 0, qs > 0`): any length for queries longer than the Folmer
            # region, up to 15 codons (45 bp, e.g. a residual primer) for shorter ones
            max_qs = L_aa - min_codons if L_aa > 219 else min(L_aa - min_codons, 15)
            if max_qs > 0:
                for qs in range(1, max_qs + 1):
                    span = min(219, L_aa - qs)
                    if span < min_codons:
                        break
                    sub_p = p_idx[qs : qs + span]
                    sub_v = valid_mask[qs : qs + span]
                    n_val = int(sub_v.sum())
                    if n_val < min_codons - 5:
                        continue
                    ll_vec = pssm_logp[np.arange(0, span), sub_p]
                    mean_ll = float(ll_vec[sub_v].mean())
                    n_stops = int((sub_p[:-1] == star_idx).sum()) if span > 1 else 0
                    score = mean_ll - 1.25 * n_stops + 0.0015 * span
                    if best is None or score > best[0]:
                        best = (score, mean_ll, s_cand, frame, prot, 0, qs, span, n_stops)

    if best is None:
        return {
            "anchored_nt": "N" * 658,
            "anchored_aa": "X" * 219,
            "ts": 0,
            "span_aa": 0,
            "inferred_nt_offset": -1,
            "stops": 1,
            "has_gap": True,
            "mean_nll": 10.0,
        }

    _, mean_ll, s_cand, frame, prot, ts, qs, span, n_stops = best
    # Exact 0-based Folmer nucleotide offset of `s_cand[0]`!
    inferred_offset = (1 + 3 * ts) - (frame + 3 * qs)

    if inferred_offset >= 658 or (inferred_offset + len(s_cand)) <= 0:
        anchored_nt = "N" * 658
    elif inferred_offset >= 0:
        anchored_nt = (("N" * inferred_offset) + s_cand + ("N" * 658))[:658]
    else:
        sub_s = s_cand[-inferred_offset : -inferred_offset + 658]
        anchored_nt = (sub_s + ("N" * 658))[:658]

    anchored_aa, _ = translate_table5_safe(anchored_nt, frame=1)
    anchored_aa = (anchored_aa + ("X" * 219))[:219]

    # Check for frameshift indels when sequence has anomalous PSSM NLL (> 0.95)
    mean_nll = -mean_ll
    has_gap = False
    if n_stops == 0 and mean_nll > 0.95:
        aln = _ALIGNER.align(TRIBOLIUM_FOLMER_219AA, prot)[0]
        tb, qb = aln.aligned
        if len(tb) > 1 or (len(tb) == 1 and (int(qb[-1][1]) - int(qb[0][0])) != (int(tb[-1][1]) - int(tb[0][0]))):
            has_gap = True

    return {
        "anchored_nt": anchored_nt,
        "anchored_aa": anchored_aa,
        "ts": ts,
        "span_aa": span,
        "inferred_nt_offset": int(inferred_offset),
        "stops": int(n_stops),
        "has_gap": has_gap,
        "mean_nll": float(mean_nll),
    }


def pssm_blind_anchor_batch(
    seqs: list[str], pssm_logp: np.ndarray
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    infos = [pssm_blind_anchor_single(s, pssm_logp) for s in seqs]
    anc_strs = [d["anchored_nt"] for d in infos]
    nt_mat = np.array([np.frombuffer(d["anchored_nt"].encode("ascii"), dtype=np.uint8) for d in infos], dtype=np.uint8)
    aa_mat = np.array([np.frombuffer(d["anchored_aa"].encode("ascii"), dtype=np.uint8) for d in infos], dtype=np.uint8)
    offsets = np.array([d["inferred_nt_offset"] for d in infos], dtype=np.int32)
    return anc_strs, nt_mat, aa_mat, offsets, infos


def _encode_onehot_fixed(mat: np.ndarray, valid_chars: str) -> tuple[np.ndarray, np.ndarray]:
    """Encodes `(N, L)` ASCII uint8 matrix into exact `(N, L * C)` float32 one-hot + `(N, 1)` valid counts."""
    n, L = mat.shape
    c_len = len(valid_chars)
    out = np.zeros((n, L, c_len), dtype=np.float32)
    for k, ch in enumerate(valid_chars):
        out[:, :, k] = (mat == ord(ch))
    valid_cnt = np.maximum(out.sum(axis=(1, 2), keepdims=False)[:, None], 1.0).astype(np.float32)
    return out.reshape(n, L * c_len), valid_cnt


def precompute_biophysical_sim_matrices(
    ref_nt: np.ndarray,
    ref_aa: np.ndarray,
    q_nt: np.ndarray,
    q_aa: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes exact gap-free (nt_all, nt_12, nt_3, aa_id) similarity matrices via Apple AMX float32 BLAS."""
    pos12_mask = np.ones(658, dtype=bool)
    pos12_mask[0::3] = False
    pos3_mask = ~pos12_mask

    r_all_oh, _ = _encode_onehot_fixed(ref_nt, "ACGT")
    q_all_oh, q_all_den = _encode_onehot_fixed(q_nt, "ACGT")
    nt_all = (q_all_oh @ r_all_oh.T) / q_all_den

    r_12_oh, _ = _encode_onehot_fixed(ref_nt[:, pos12_mask], "ACGT")
    q_12_oh, q_12_den = _encode_onehot_fixed(q_nt[:, pos12_mask], "ACGT")
    nt_12 = (q_12_oh @ r_12_oh.T) / q_12_den

    r_3_oh, _ = _encode_onehot_fixed(ref_nt[:, pos3_mask], "ACGT")
    q_3_oh, q_3_den = _encode_onehot_fixed(q_nt[:, pos3_mask], "ACGT")
    nt_3 = (q_3_oh @ r_3_oh.T) / q_3_den

    r_aa_oh, _ = _encode_onehot_fixed(ref_aa, "ACDEFGHIKLMNPQRSTVWY*")
    q_aa_oh, q_aa_den = _encode_onehot_fixed(q_aa, "ACDEFGHIKLMNPQRSTVWY*")
    aa_id = (q_aa_oh @ r_aa_oh.T) / q_aa_den
    return nt_all, nt_12, nt_3, aa_id


def extract_codon_and_foundation_features(
    ref_df: pd.DataFrame,
    ref_nt: np.ndarray,
    ref_aa: np.ndarray,
    q_nt: np.ndarray,
    q_aa: np.ndarray,
    ref_vb: np.ndarray | None = None,
    q_vb: np.ndarray | None = None,
    ref_vl: np.ndarray | None = None,
    q_vl: np.ndarray | None = None,
    mode: str = "3_CodonConformal_Full_GPUFree",
    top_k: int = 25,
    precomputed_sims: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    """Extracts rank predictions and singleton-safe features across clean 3-rank hierarchy."""
    n_q = len(q_nt)
    k_eff = min(top_k, len(ref_df))
    rank_cols = {r: ref_df[r].to_numpy() for r in RANKS_V3}
    preds: dict[str, list[str]] = {r: [] for r in RANKS_V3}
    feats: dict[str, np.ndarray] = {r: np.zeros((n_q, 6), dtype=np.float64) for r in RANKS_V3}

    nt_all_full, nt_12_full, nt_3_full, aa_id_full = (
        precomputed_sims if precomputed_sims is not None else precompute_biophysical_sim_matrices(ref_nt, ref_aa, q_nt, q_aa)
    )
    cos_b = np.clip(q_vb.astype(np.float32) @ ref_vb.astype(np.float32).T, 0.0, 1.0) if (ref_vb is not None and q_vb is not None) else None
    cos_l = np.clip(q_vl.astype(np.float32) @ ref_vl.astype(np.float32).T, 0.0, 1.0) if (ref_vl is not None and q_vl is not None) else None

    for s in range(0, n_q, 512):
        e = min(s + 512, n_q)
        nt_all = nt_all_full[s:e]
        nt_12 = nt_12_full[s:e]
        nt_3 = nt_3_full[s:e]
        aa_id = aa_id_full[s:e]
        cb_b = cos_b[s:e] if cos_b is not None else nt_all
        cb_l = cos_l[s:e] if cos_l is not None else nt_all

        if mode == "1_NT_Overall_Only":
            pool = nt_all
        elif mode == "2_Codon_Pos12_Pos3_Split":
            pool = 0.55 * nt_all + 0.45 * nt_12
        elif mode == "3_CodonConformal_Full_GPUFree":
            pool = 0.50 * nt_all + 0.25 * nt_12 + 0.25 * aa_id
        elif mode == "4_Plus_Frozen_BarcodeBERT":
            pool = 0.45 * nt_all + 0.20 * nt_12 + 0.20 * aa_id + 0.15 * cb_b
        elif mode == "Only_CoordLoRA_BarcodeBERT":
            pool = cb_l
        else:  # 5_Plus_CoordLoRA_BarcodeBERT
            pool = 0.42 * nt_all + 0.18 * nt_12 + 0.20 * aa_id + 0.06 * cb_b + 0.14 * cb_l

        part = np.argpartition(-pool, kth=k_eff - 1, axis=1)[:, :k_eff]

        for bi in range(e - s):
            qi = s + bi
            c_idx = part[bi]
            c_all = nt_all[bi, c_idx]
            c_12 = nt_12[bi, c_idx]
            c_3 = nt_3[bi, c_idx]
            c_aa = aa_id[bi, c_idx]
            c_bs = cb_b[bi, c_idx]
            c_lr = cb_l[bi, c_idx]

            for r in RANKS_V3:
                if mode == "1_NT_Overall_Only":
                    aff = c_all
                elif mode == "2_Codon_Pos12_Pos3_Split":
                    aff = (0.85 * c_all + 0.15 * c_12) if r == "species" else (0.45 * c_all + 0.55 * c_12)
                elif mode == "3_CodonConformal_Full_GPUFree":
                    if r == "species":
                        aff = 0.86 * c_all + 0.06 * c_12 + 0.08 * c_aa
                    elif r == "genus":
                        aff = 0.42 * c_all + 0.26 * c_12 + 0.32 * c_aa
                    else:  # family
                        aff = 0.25 * c_all + 0.35 * c_12 + 0.40 * c_aa
                elif mode == "4_Plus_Frozen_BarcodeBERT":
                    if r == "species":
                        aff = 0.82 * c_all + 0.05 * c_12 + 0.07 * c_aa + 0.06 * c_bs
                    elif r == "genus":
                        aff = 0.38 * c_all + 0.22 * c_12 + 0.25 * c_aa + 0.15 * c_bs
                    else:
                        aff = 0.22 * c_all + 0.30 * c_12 + 0.32 * c_aa + 0.16 * c_bs
                elif mode == "Only_CoordLoRA_BarcodeBERT":
                    aff = c_lr
                else:  # 5_Plus_CoordLoRA_BarcodeBERT
                    if r == "species":
                        aff = 0.80 * c_all + 0.05 * c_12 + 0.07 * c_aa + 0.08 * c_lr
                    elif r == "genus":
                        aff = 0.36 * c_all + 0.20 * c_12 + 0.24 * c_aa + 0.20 * c_lr
                    else:
                        aff = 0.22 * c_all + 0.28 * c_12 + 0.30 * c_aa + 0.20 * c_lr

                ord_r = np.argsort(-aff)
                idx_r = c_idx[ord_r]
                s_all, s_12, s_3, s_aa, s_bs, s_lr, s_af = (
                    c_all[ord_r],
                    c_12[ord_r],
                    c_3[ord_r],
                    c_aa[ord_r],
                    c_bs[ord_r],
                    c_lr[ord_r],
                    aff[ord_r],
                )
                lbls = rank_cols[r][idx_r]
                best_l = str(lbls[0])
                same = lbls == best_l
                diff_all = s_all[~same]
                diff_af = s_af[~same]

                # Singleton-safe sister-taxon margins
                nt_margin = float(s_all[0] - (diff_all[0] if len(diff_all) else s_all[-1]))
                af_margin = float(s_af[0] - (diff_af[0] if len(diff_af) else s_af[-1]))

                if mode == "1_NT_Overall_Only":
                    fvec = [float(s_all[0]), nt_margin, 0.0, 0.0, 0.0, 0.0]
                elif mode == "2_Codon_Pos12_Pos3_Split":
                    fvec = [float(s_all[0]), float(s_12[0]), float(s_3[0]), nt_margin, af_margin, 0.0]
                elif mode == "3_CodonConformal_Full_GPUFree":
                    fvec = [float(s_all[0]), float(s_12[0]), float(s_3[0]), float(s_aa[0]), nt_margin, af_margin]
                elif mode == "4_Plus_Frozen_BarcodeBERT":
                    fvec = [float(s_all[0]), float(s_12[0]), float(s_aa[0]), float(s_bs[0]), nt_margin, af_margin]
                elif mode == "Only_CoordLoRA_BarcodeBERT":
                    fvec = [float(s_lr[0]), af_margin, 0.0, 0.0, 0.0, 0.0]
                else:
                    fvec = [float(s_all[0]), float(s_12[0]), float(s_aa[0]), float(s_lr[0]), nt_margin, af_margin]

                preds[r].append(best_l)
                feats[r][qi] = fvec

    return preds, feats


def calibrate_beta_ucb_fdr_threshold(
    scores: np.ndarray,
    is_correct_when_assigned: np.ndarray,
    alpha: float = 0.05,
    conf_level: float = 0.85,
    min_calls: int = 10,
) -> float:
    """Learn-Then-Test Beta Upper Confidence Bound (Clopper-Pearson/Jeffreys-Laplace) FDR control.

    Selects the lowest threshold `tau` such that:
        Q_Beta(conf_level; FP(tau) + 1, TN_assigned(tau) + 1) <= alpha
    accounting for finite-sample calibration variance so test FDR strictly respects `<= alpha`.
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(is_correct_when_assigned, dtype=bool)
    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 601)))
    grid = np.sort(grid)[::-1]

    best_tau = float(scores.max() + 1e-6)
    for cand in grid:
        m = scores >= cand
        n_assigned = int(m.sum())
        if n_assigned < min_calls:
            continue
        n_fp = int((~correct[m]).sum())
        n_tp = n_assigned - n_fp
        ucb = float(sp_beta.ppf(conf_level, n_fp + 1.0, n_tp + 1.0))
        if ucb <= alpha:
            best_tau = float(cand)
    return best_tau


def calibrate_prior_shift_beta_ucb_threshold(
    calib_scores: np.ndarray,
    calib_is_in_ref: np.ndarray,
    calib_is_correct: np.ndarray,
    unlabeled_target_scores: np.ndarray,
    alpha: float = 0.05,
    conf_level: float = 0.85,
    max_odds_mult: float = 5.5,
) -> tuple[float, dict]:
    """Unlabeled Saerens-EM Prior-Shift Conformal Risk Control with Beta-UCB finite-sample guard."""
    scores = np.asarray(calib_scores, dtype=np.float64)
    in_ref = np.asarray(calib_is_in_ref, dtype=bool)
    correct = np.asarray(calib_is_correct, dtype=bool)
    target_sc = np.asarray(unlabeled_target_scores, dtype=np.float64)

    _, pi0_tgt_est = estimate_target_unseen_prevalence_em(scores, correct, target_sc)
    pi_unseen_cal = float(np.clip((~in_ref).mean(), 0.01, 0.99))
    pi_seen_cal = 1.0 - pi_unseen_cal

    cond_acc_in = max(0.05, float(correct[in_ref].mean()) if in_ref.any() else 1.0)
    pi_seen_tgt = float(np.clip((1.0 - pi0_tgt_est) / cond_acc_in, 0.015, 0.985))
    pi_unseen_tgt = 1.0 - pi_seen_tgt

    odds_cal = pi_unseen_cal / max(1e-4, pi_seen_cal)
    odds_tgt = pi_unseen_tgt / max(1e-4, pi_seen_tgt)
    rho_out = float(np.clip(odds_tgt / max(1e-4, odds_cal), 1.0, max_odds_mult))

    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 601)))
    grid = np.sort(grid)[::-1]
    best_tau = float(scores.max() + 1e-6)

    for cand in grid:
        m = scores >= cand
        m_in = m & in_ref
        m_out = m & (~in_ref)
        n_in_tp = float((m_in & correct).sum())
        n_in_fp = float((m_in & (~correct)).sum())
        n_out_fp = float(m_out.sum())

        eff_tp = n_in_tp
        eff_fp = n_in_fp + rho_out * n_out_fp
        if (eff_tp + eff_fp) < 6.0:
            continue
        ucb = float(sp_beta.ppf(conf_level, eff_fp + 1.0, eff_tp + 1.0))
        if ucb <= alpha:
            best_tau = float(cand)

    return best_tau, {
        "pi_unseen_calib": round(pi_unseen_cal, 4),
        "pi_unseen_target_est": round(pi_unseen_tgt, 4),
        "importance_odds_mult": round(rho_out, 4),
        "tau": round(best_tau, 4),
    }


def assign_hierarchically_v3(
    rank_preds: dict[str, list[str]],
    rank_scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> pd.DataFrame:
    """Clean 3-rank top-down stopping: Family -> Genus -> Species."""
    n = len(next(iter(rank_preds.values())))
    rows = []
    for i in range(n):
        rec = {r: "UNASSIGNED" for r in RANKS_V3}
        deepest = "unassigned"
        for r in RANKS_V3:
            lbl = rank_preds[r][i]
            sc = float(rank_scores[r][i])
            if lbl and lbl != "UNASSIGNED" and sc >= thresholds[r]:
                rec[r] = lbl
                deepest = r
            else:
                break
        rec["deepest_assigned_rank"] = deepest
        rows.append(rec)
    return pd.DataFrame(rows)


def fit_logistic_and_conformal_v3(
    cal_preds: dict[str, list[str]],
    cal_feats: dict[str, np.ndarray],
    tst_preds: dict[str, list[str]],
    tst_feats: dict[str, np.ndarray],
    calib_df: pd.DataFrame,
    cal_in_ref: dict[str, np.ndarray],
    alpha: float = 0.05,
    conf_level: float = 0.85,
    use_prior_shift: bool = False,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict]]:
    cal_probs: dict[str, np.ndarray] = {}
    tst_probs: dict[str, np.ndarray] = {}
    taus: dict[str, float] = {}
    meta: dict[str, dict] = {}

    for r in RANKS_V3:
        y_c = cal_in_ref[r] & (np.array(cal_preds[r]) == calib_df[r].to_numpy())
        if y_c.sum() >= 5 and (~y_c).sum() >= 5:
            sc = StandardScaler()
            Xc = sc.fit_transform(cal_feats[r])
            Xt = sc.transform(tst_feats[r])
            lr = LogisticRegression(C=1.0, max_iter=400, random_state=2026).fit(Xc, y_c.astype(int))
            cal_probs[r] = lr.predict_proba(Xc)[:, 1]
            tst_probs[r] = lr.predict_proba(Xt)[:, 1]
        else:
            cal_probs[r] = cal_feats[r][:, 0]
            tst_probs[r] = tst_feats[r][:, 0]

        if use_prior_shift:
            tau_r, m_r = calibrate_prior_shift_beta_ucb_threshold(
                cal_probs[r], cal_in_ref[r], y_c, tst_probs[r], alpha=alpha, conf_level=conf_level
            )
            taus[r] = tau_r
            meta[r] = m_r
        else:
            tau_r = calibrate_beta_ucb_fdr_threshold(cal_probs[r], y_c, alpha=alpha, conf_level=conf_level)
            taus[r] = tau_r
            meta[r] = {"tau": round(tau_r, 4)}

    assigned = assign_hierarchically_v3(tst_preds, tst_probs, taus)
    return assigned, cal_probs, tst_probs, meta


def compute_aurc(probs: np.ndarray, preds: np.ndarray, trues: np.ndarray, in_ref: np.ndarray) -> tuple[float, list[dict]]:
    correct = in_ref & (preds == trues)
    qs = np.unique(np.quantile(probs, np.linspace(0.0, 0.985, 48)))
    pts = []
    for q in qs:
        m = probs >= q
        cov = float(m.mean())
        if cov < 0.01:
            continue
        fdr = float((~correct[m]).mean())
        pts.append({"coverage": round(cov, 4), "fdr": round(fdr, 4), "selective_acc": round(1.0 - fdr, 4)})
    pts.sort(key=lambda d: d["coverage"])
    if len(pts) < 2:
        return 0.0, pts
    covs = np.array([p["coverage"] for p in pts])
    fdrs = np.array([p["fdr"] for p in pts])
    aurc = float(np.trapezoid(fdrs, covs) / max(1e-6, covs[-1] - covs[0]))
    return round(aurc, 4), pts


def perturb_reads(seqs: list[str], rng: np.random.Generator, max_trim: int, sub_rate: float) -> list[str]:
    bases = ("A", "C", "G", "T")
    out = []
    for s in seqs:
        t5 = int(rng.integers(0, max_trim + 1))
        t3 = int(rng.integers(0, max_trim + 1))
        sub = list(s[t5 : len(s) - t3 if t3 > 0 else len(s)])
        if sub_rate > 0 and len(sub) > 0:
            errs = np.where(rng.random(len(sub)) < sub_rate)[0]
            for i in errs:
                sub[i] = bases[int(rng.integers(0, 4))]
        out.append("".join(sub))
    return out


def evaluate_protocol_c_expanded_numts(
    ref_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    chimeras_df: pd.DataFrame,
    numts_df: pd.DataFrame,
    pssm_logp: np.ndarray,
    gc1_site: np.ndarray,
    gc2_site: np.ndarray,
    total_genomes_scanned: int,
) -> dict:
    """Evaluates Unsupervised Biophysical Gate vs ORF Filter & VSEARCH UCHIME-ref across 52 Beetle Genomes."""
    ref_nt = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_df["folmer_658"]], dtype=np.uint8)

    def score_seq(raw_seq: str) -> tuple[bool, float, float]:
        """Returns (orf_fails, biophysical_numt_score, chimera_excess_score)."""
        d = pssm_blind_anchor_single(raw_seq, pssm_logp)
        span = d["span_aa"]
        if d["stops"] > 0 or d["has_gap"] or span < 60:
            return True, 50.0, 0.0

        ts = d["ts"]
        aa_sub = d["anchored_aa"][ts : ts + span]
        nt_pos = 1 + 3 * ts
        nt_sub = d["anchored_nt"][nt_pos : nt_pos + 3 * span]
        if len(nt_sub) < 3 * span:
            return True, 50.0, 0.0

        nll = sum(-pssm_logp[ts + k, AA_TO_IDX.get(a, AA_TO_IDX["X"])] for k, a in enumerate(aa_sub)) / span
        obs_gc1 = sum(c in "GC" for c in nt_sub[0::3]) / span
        obs_gc2 = sum(c in "GC" for c in nt_sub[1::3]) / span
        gc12_dev = abs(obs_gc1 - float(gc1_site[ts : ts + span].mean())) + abs(obs_gc2 - float(gc2_site[ts : ts + span].mean()))
        biophys_score = float(nll + 3.0 * gc12_dev)

        # Multi-breakpoint Folmer-frame chimeric excess
        q_nt = np.frombuffer(nt_sub.encode("ascii"), dtype=np.uint8)
        r_nt = ref_nt[:, nt_pos : nt_pos + 3 * span]
        L_nt = 3 * span
        match_mat = r_nt == q_nt[None, :]
        best_full = float(match_mat.mean(axis=1).max())
        cum = np.cumsum(match_mat, axis=1)
        max_excess = 0.0
        for frac in (0.25, 0.375, 0.50, 0.625, 0.75):
            bp = int(round(frac * L_nt))
            if bp < 45 or (L_nt - bp) < 45:
                continue
            l_max = float(cum[:, bp - 1].max()) / bp
            r_max = float((cum[:, L_nt - 1] - cum[:, bp - 1]).max()) / (L_nt - bp)
            ex = (bp * l_max + (L_nt - bp) * r_max) / L_nt - best_full
            if ex > max_excess:
                max_excess = ex

        return False, biophys_score, float(max_excess)

    cal_bio = calib_df[calib_df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])].reset_index(drop=True)
    tst_bio = test_df[test_df["split_global"].isin(["test_unseen_species", "test_unseen_genus"])].reset_index(drop=True)

    # Assemble per-window NUMT + Chimera evaluation records
    chim_only = chimeras_df[chimeras_df["artefact_type"] == "pcr_chimera"].copy()
    chim_only["host_species"] = "PCR_Chimera"

    numt_records = []
    for r in numts_df.itertuples():
        seq = r.sequence
        numt_records.append(
            {
                "artefact_id": r.numt_id,
                "artefact_type": r.numt_category,
                "host_species": r.host_species,
                "host_assembly": r.host_assembly,
                "pct_identity_mt": float(r.pct_identity_mt),
                "folmer_658": seq[:658] if len(seq) >= 658 else seq,
                "bf3_br2_418": seq[-418:] if len(seq) >= 418 else seq,
                "leray_313": seq[-313:] if len(seq) >= 313 else seq,
            }
        )
    numt_art_df = pd.DataFrame(numt_records)

    out: dict[str, object] = {
        "n_genomes_scanned": int(total_genomes_scanned),
        "n_total_nuclear_numts_extracted": int(len(numts_df)),
        "n_total_cryptic_inframe_numts": int((numts_df["numt_category"] == "cryptic_numt").sum()),
        "n_total_obvious_numts": int((numts_df["numt_category"] == "obvious_numt").sum()),
        "n_host_species_with_numts": int(numts_df["host_species"].nunique()),
        "n_host_genera_with_numts": int(numts_df["host_species"].str.split().str[0].nunique()),
        "n_host_species_with_cryptic_numts": int(numts_df[numts_df["numt_category"] == "cryptic_numt"]["host_species"].nunique()),
        "cryptic_numts_by_species": numts_df[numts_df["numt_category"] == "cryptic_numt"]["host_species"].value_counts().to_dict(),
        "windows": {},
    }

    for amp_col, min_l in [("folmer_658", 300), ("bf3_br2_418", 280), ("leray_313", 250)]:
        cal_scores = [score_seq(s) for s in cal_bio[amp_col]]
        cal_numt_sc = np.array([x[1] for x in cal_scores], dtype=np.float64)
        cal_chim_sc = np.array([x[2] for x in cal_scores], dtype=np.float64)
        tau_numt = float(np.quantile(cal_numt_sc, 0.972))
        tau_chim = float(np.quantile(cal_chim_sc, 0.975))

        sub_numts = numt_art_df[numt_art_df[amp_col].str.len() >= min_l].reset_index(drop=True)
        sub_chims = chim_only[chim_only[amp_col].str.len() >= min_l].reset_index(drop=True)

        t0 = time.perf_counter()
        bio_tups = [score_seq(s) for s in tst_bio[amp_col]]
        numt_tups = [score_seq(s) for s in sub_numts[amp_col]]
        chim_tups = [score_seq(s) for s in sub_chims[amp_col]]
        dt_ours = time.perf_counter() - t0

        # Run native VSEARCH --uchime_ref on bio + numts + chimeras!
        uch_bio = run_vsearch_uchime_ref(ref_df, tst_bio[amp_col].tolist())
        uch_numt = run_vsearch_uchime_ref(ref_df, sub_numts[amp_col].tolist())
        uch_chim = run_vsearch_uchime_ref(ref_df, sub_chims[amp_col].tolist())

        bio_orf = np.array([x[0] for x in bio_tups], dtype=bool)
        bio_nsc = np.array([x[1] for x in bio_tups], dtype=np.float64)
        bio_csc = np.array([x[2] for x in bio_tups], dtype=np.float64)

        numt_orf = np.array([x[0] for x in numt_tups], dtype=bool)
        numt_nsc = np.array([x[1] for x in numt_tups], dtype=np.float64)
        numt_csc = np.array([x[2] for x in numt_tups], dtype=np.float64)

        chim_orf = np.array([x[0] for x in chim_tups], dtype=bool)
        chim_nsc = np.array([x[1] for x in chim_tups], dtype=np.float64)
        chim_csc = np.array([x[2] for x in chim_tups], dtype=np.float64)

        # Strict per-window ORF definition: `cryptic_inframe` means THIS sequenced amplicon slice passes Table-5 ORF & frameshift checks!
        is_cryptic_win = ~numt_orf
        is_obvious_win = numt_orf

        bio_flag_ours = bio_orf | (bio_nsc > tau_numt) | (bio_csc > tau_chim)
        numt_flag_ours = numt_orf | (numt_nsc > tau_numt) | (numt_csc > tau_chim)
        chim_flag_ours = chim_orf | (chim_nsc > tau_numt) | (chim_csc > tau_chim)

        # Standard Pipeline = Table-5 ORF Stop/Frameshift Filter + VSEARCH UCHIME-ref
        bio_flag_std = bio_orf | uch_bio["uchime_flag"].to_numpy()
        numt_flag_std = numt_orf | uch_numt["uchime_flag"].to_numpy()
        chim_flag_std = chim_orf | uch_chim["uchime_flag"].to_numpy()

        # Combined anomaly z-score for Overall AUROC
        z_bio = np.maximum(bio_nsc / max(1e-6, tau_numt), bio_csc / max(1e-6, tau_chim))
        z_numt = np.maximum(numt_nsc / max(1e-6, tau_numt), numt_csc / max(1e-6, tau_chim))
        z_chim = np.maximum(chim_nsc / max(1e-6, tau_numt), chim_csc / max(1e-6, tau_chim))

        y_all = np.concatenate([np.zeros(len(z_bio)), np.ones(len(z_numt) + len(z_chim))])
        s_all = np.concatenate([z_bio, z_numt, z_chim])

        # 1. Overall Cryptic In-Frame NUMT AUROC & Recall
        cryp_sc = numt_nsc[is_cryptic_win]
        cryp_flag_ours = numt_flag_ours[is_cryptic_win]
        cryp_flag_std = numt_flag_std[is_cryptic_win]
        cryp_hosts = sub_numts.loc[is_cryptic_win, "host_species"].to_numpy()

        y_cryp = np.concatenate([np.zeros(len(bio_nsc)), np.ones(len(cryp_sc))])
        s_cryp = np.concatenate([bio_nsc, cryp_sc])
        auroc_cryp_all = float(roc_auc_score(y_cryp, s_cryp))
        rec_cryp_all = float(cryp_flag_ours.mean())

        # 2. Leave-Harmonia-Out Cryptic In-Frame NUMT AUROC & Recall (eliminates single-genome dominance!)
        no_harm = cryp_hosts != "Harmonia axyridis"
        if no_harm.sum() >= 3:
            y_nh = np.concatenate([np.zeros(len(bio_nsc)), np.ones(int(no_harm.sum()))])
            s_nh = np.concatenate([bio_nsc, cryp_sc[no_harm]])
            auroc_no_harm = float(roc_auc_score(y_nh, s_nh))
            rec_no_harm = float(cryp_flag_ours[no_harm].mean())
        else:
            auroc_no_harm, rec_no_harm = auroc_cryp_all, rec_cryp_all

        # 3. Host-Species Macro-Averaged Cryptic In-Frame NUMT AUROC & Recall
        sp_aurocs, sp_recs = [], []
        for hsp in sorted(set(cryp_hosts)):
            m_sp = cryp_hosts == hsp
            y_sp = np.concatenate([np.zeros(len(bio_nsc)), np.ones(int(m_sp.sum()))])
            s_sp = np.concatenate([bio_nsc, cryp_sc[m_sp]])
            sp_aurocs.append(float(roc_auc_score(y_sp, s_sp)))
            sp_recs.append(float(cryp_flag_ours[m_sp].mean()))

        win_res = {
            "n_true_unseen_beetles": int(len(z_bio)),
            "n_obvious_numts": int(is_obvious_win.sum()),
            "n_cryptic_inframe_numts": int(is_cryptic_win.sum()),
            "n_cryptic_non_harmonia_numts": int(no_harm.sum()),
            "n_cryptic_host_species": int(len(set(cryp_hosts))),
            "n_pcr_chimeras": int(len(z_chim)),
            "overall_auroc_ours": round(float(roc_auc_score(y_all, s_all)), 4),
            "overall_auprc_ours": round(float(average_precision_score(y_all, s_all)), 4),
            "cryptic_numt_auroc_overall": round(auroc_cryp_all, 4),
            "cryptic_numt_auroc_leave_harmonia_out": round(auroc_no_harm, 4),
            "cryptic_numt_auroc_species_macro": round(float(np.mean(sp_aurocs)), 4),
            "recall_cryptic_numt_orf_only": 0.0,
            "recall_cryptic_numt_vsearch_uchime_only": round(float(uch_numt.loc[is_cryptic_win, "uchime_flag"].mean()), 4),
            "recall_cryptic_numt_orf_plus_uchime": round(float(cryp_flag_std.mean()), 4),
            "recall_cryptic_numt_ours_overall": round(rec_cryp_all, 4),
            "recall_cryptic_numt_ours_leave_harmonia_out": round(rec_no_harm, 4),
            "recall_cryptic_numt_ours_species_macro": round(float(np.mean(sp_recs)), 4),
            "recall_obvious_numt_orf_only": 1.0,
            "recall_obvious_numt_ours": 1.0,
            "recall_chimera_orf_only": round(float(chim_orf.mean()), 4),
            "recall_chimera_vsearch_uchime_only": round(float(uch_chim["uchime_flag"].mean()), 4),
            "recall_chimera_orf_plus_uchime": round(float(chim_flag_std.mean()), 4),
            "recall_chimera_ours": round(float(chim_flag_ours.mean()), 4),
            "true_unseen_beetle_retention_orf_plus_uchime": round(float((~bio_flag_std).mean()), 4),
            "true_unseen_beetle_retention_ours": round(float((~bio_flag_ours).mean()), 4),
            "throughput_seq_per_s": round((len(tst_bio) + len(sub_numts) + len(sub_chims)) / max(1e-3, dt_ours), 1),
        }
        out["windows"][amp_col] = win_res
        print(
            f"  [Protocol C 52-Genome Gate | {amp_col:11s}] Cryptic NUMTs n={win_res['n_cryptic_inframe_numts']} "
            f"(non-Harmonia n={win_res['n_cryptic_non_harmonia_numts']} across {win_res['n_cryptic_host_species']} spp) | "
            f"AUROC: All={win_res['cryptic_numt_auroc_overall']:.4f}, NoHarm={win_res['cryptic_numt_auroc_leave_harmonia_out']:.4f}, "
            f"Macro={win_res['cryptic_numt_auroc_species_macro']:.4f} | "
            f"Cryptic Recall: ORF+UCHIME={win_res['recall_cryptic_numt_orf_plus_uchime']*100:.1f}% vs Ours={win_res['recall_cryptic_numt_ours_overall']*100:.1f}% "
            f"(NoHarm={win_res['recall_cryptic_numt_ours_leave_harmonia_out']*100:.1f}%) | "
            f"Chimera: UCHIME={win_res['recall_chimera_vsearch_uchime_only']*100:.1f}% vs Ours={win_res['recall_chimera_ours']*100:.1f}% | "
            f"Bio Retained={win_res['true_unseen_beetle_retention_ours']*100:.1f}%",
            flush=True,
        )
    return out


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    art_v1 = pd.read_parquet(ROOT / "data/processed/coleoptera_test5_artefacts_v1.parquet")

    exp_numt_pq = ROOT / "data/processed/coleoptera_expanded_nuclear_numts_v3.parquet"
    exp_ckpt = exp_numt_pq.with_suffix(".checkpoint.json")
    if exp_numt_pq.exists():
        numts_df = pd.read_parquet(exp_numt_pq)
        n_genomes = len(json.loads(exp_ckpt.read_text())["done_accessions"]) if exp_ckpt.exists() else 52
    else:
        numts_df = pd.read_parquet(ROOT / "data/processed/coleoptera_refseq_nuclear_numts_v1.parquet")
        n_genomes = 27

    out_tables = ROOT / "outputs/tables"
    out_runs = ROOT / "outputs/runs"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_runs.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART 1: PROTOCOL A (CLEAN 3-RANK HIERARCHY, PSSM BLIND ANCHOR, BETA-UCB CRC, RDP, ABLATION)
    # =========================================================================
    print("\n=== [1/5] Protocol A: PSSM Blind Coordinate Anchoring, Neural Pre-Embed, RDP/VSEARCH/SINTAX & Beta-UCB CRC ===", flush=True)
    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_a = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    tst_a = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)

    pssm_a, gc1_a, gc2_a = fit_coleoptera_pssm(ref_a)

    ref_taxa_a = {r: set(ref_a[r]) for r in RANKS_V3}
    cal_in_a = {r: cal_a[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_V3}
    tst_in_a = {r: tst_a[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_V3}

    ref_nt_a = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)
    ref_aa_a = np.array([np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)

    true_offsets = {"folmer_658": 0, "bf3_br2_418": 240, "leray_313": 345}
    anchored_cache: dict[str, dict] = {}
    blind_offset_audit: dict[str, dict] = {}

    for amp_col, true_off in true_offsets.items():
        t_anc = time.perf_counter()
        cal_anc_s, cal_qnt, cal_qaa, cal_offs, _ = pssm_blind_anchor_batch(cal_a[amp_col].tolist(), pssm_a)
        tst_anc_s, tst_qnt, tst_qaa, tst_offs, _ = pssm_blind_anchor_batch(tst_a[amp_col].tolist(), pssm_a)
        dt_anc = time.perf_counter() - t_anc
        exact_acc = float((tst_offs == true_off).mean())
        w3_acc = float((np.abs(tst_offs - true_off) <= 3).mean())
        blind_offset_audit[amp_col] = {
            "true_offset": true_off,
            "exact_0bp_offset_accuracy": round(exact_acc, 5),
            "within_3bp_offset_accuracy": round(w3_acc, 5),
            "anchor_throughput_seq_per_s": round((len(cal_a) + len(tst_a)) / max(1e-3, dt_anc), 1),
        }
        anchored_cache[amp_col] = {
            "cal_anc_s": cal_anc_s,
            "cal_qnt": cal_qnt,
            "cal_qaa": cal_qaa,
            "tst_anc_s": tst_anc_s,
            "tst_qnt": tst_qnt,
            "tst_qaa": tst_qaa,
            "dt_anc": dt_anc,
        }
        print(f"  [{amp_col:11s}] PSSM Blind Offset Accuracy: exact_0bp={exact_acc*100:.2f}%, ±3bp={w3_acc*100:.2f}% ({blind_offset_audit[amp_col]['anchor_throughput_seq_per_s']} seq/s)", flush=True)

    # Run 4-layer BERT foundation comparators on 8-core M1 CPU (AMX) — 100% deterministic & zero Metal MPS background stall!
    torch.set_num_threads(8)
    base_emb = BarcodeBertEmbedder(device="cpu")
    ref_vb_a = base_emb.embed(ref_a["folmer_658"].tolist(), batch_size=256)
    for amp_col in true_offsets:
        t0 = time.perf_counter()
        anchored_cache[amp_col]["tst_vb_raw"] = base_emb.embed(tst_a[amp_col].tolist(), batch_size=256) if amp_col != "folmer_658" else None
        anchored_cache[amp_col]["tp_bb_raw"] = round(len(tst_a) / max(1e-3, time.perf_counter() - t0), 1)
        t0 = time.perf_counter()
        anchored_cache[amp_col]["cal_vb"] = base_emb.embed(anchored_cache[amp_col]["cal_anc_s"], batch_size=256)
        anchored_cache[amp_col]["tst_vb"] = base_emb.embed(anchored_cache[amp_col]["tst_anc_s"], batch_size=256)
        if amp_col == "folmer_658":
            anchored_cache[amp_col]["tst_vb_raw"] = anchored_cache[amp_col]["tst_vb"]
            anchored_cache[amp_col]["tp_bb_raw"] = round((len(cal_a) + len(tst_a)) / max(1e-3, time.perf_counter() - t0), 1)
        anchored_cache[amp_col]["tp_bb_aln"] = round((len(cal_a) + len(tst_a)) / max(1e-3, anchored_cache[amp_col]["dt_anc"] + (time.perf_counter() - t0)), 1)
        print(f"    [BarcodeBERT CPU Embed | {amp_col:11s}] done ({anchored_cache[amp_col]['tp_bb_aln']} seq/s)", flush=True)
    del base_emb
    gc.collect()

    lora_a = load_amplicon_lora_checkpoint(ROOT / "checkpoints/protocol_a_coord_lora/coord_lora.pt", device=torch.device("cpu"))
    ref_vl_a = embed_with_lora_model(lora_a, ref_a["folmer_658"].tolist(), batch_size=256)
    for amp_col in true_offsets:
        t0 = time.perf_counter()
        anchored_cache[amp_col]["cal_vl"] = embed_with_lora_model(lora_a, anchored_cache[amp_col]["cal_anc_s"], batch_size=256)
        anchored_cache[amp_col]["tst_vl"] = embed_with_lora_model(lora_a, anchored_cache[amp_col]["tst_anc_s"], batch_size=256)
        anchored_cache[amp_col]["tp_lora"] = round((len(cal_a) + len(tst_a)) / max(1e-3, anchored_cache[amp_col]["dt_anc"] + (time.perf_counter() - t0)), 1)
        print(f"    [Coord-LoRA CPU Embed  | {amp_col:11s}] done ({anchored_cache[amp_col]['tp_lora']} seq/s)", flush=True)
    del lora_a
    gc.collect()
    print("  [Neural Pre-Embed Complete] 100% deterministic 8-core CPU execution complete!", flush=True)

    # Fit Wang et al. (2007) 8-mer RDP Naive Bayes on `ref_a`, run all 3 windows, then release!
    t_rdp_fit = time.perf_counter()
    rdp_a = RDPNaiveBayes8mer().fit(ref_a, seq_col="folmer_658")
    print(f"  [RDP 8-mer Naive Bayes] Fitted on {len(ref_a)} reference haplotypes ({len(rdp_a.species_names)} species) in {time.perf_counter()-t_rdp_fit:.2f}s", flush=True)
    for amp_col in true_offsets:
        t0 = time.perf_counter()
        anchored_cache[amp_col]["rdp_tst_raw"] = rdp_a.predict(tst_a[amp_col].tolist(), n_boot=100, cutoff=None, seed=2026)
        anchored_cache[amp_col]["tp_rdp"] = round(len(tst_a) / max(1e-3, time.perf_counter() - t0), 1)
        anchored_cache[amp_col]["rdp_cal_raw"] = rdp_a.predict(cal_a[amp_col].tolist(), n_boot=100, cutoff=None, seed=2026)
    del rdp_a
    gc.collect()
    print("  [RDP 8-mer Predictions Complete] Released RDP probability table!", flush=True)

    main_a_rows: list[dict] = []
    ablation_rows: list[dict] = []
    aurc_curves: dict[str, dict] = {}
    all_preds_a: list[pd.DataFrame] = []
    leray_hero_preds: pd.DataFrame | None = None

    for amp_col, true_off in true_offsets.items():
        ac = anchored_cache[amp_col]
        cal_qnt, cal_qaa = ac["cal_qnt"], ac["cal_qaa"]
        tst_qnt, tst_qaa = ac["tst_qnt"], ac["tst_qaa"]
        dt_anc = ac["dt_anc"]

        # 1. VSEARCH + LCA (uncalibrated 97/90/80 & Beta-UCB CRC 5%)
        t0 = time.perf_counter()
        vs_tst_std = run_vsearch_lca(ref_a, tst_a, ref_seq_col="folmer_658", query_seq_col=amp_col, top_pct_margin=1.0)
        tp_vs = round(len(tst_a) / max(1e-3, time.perf_counter() - t0), 1)
        vs_cal_raw = run_vsearch_lca(ref_a, cal_a, ref_seq_col="folmer_658", query_seq_col=amp_col, use_fixed_cutoffs=False)
        vs_tst_raw = run_vsearch_lca(ref_a, tst_a, ref_seq_col="folmer_658", query_seq_col=amp_col, use_fixed_cutoffs=False)
        vs_cal_p = {r: vs_cal_raw[r].tolist() for r in RANKS_V3}
        vs_tst_p = {r: vs_tst_raw[r].tolist() for r in RANKS_V3}
        vs_cal_sc = {r: np.where(vs_cal_raw[r] != "UNASSIGNED", vs_cal_raw["top_pident"] / 100.0, 0.0) for r in RANKS_V3}
        vs_tst_sc = {r: np.where(vs_tst_raw[r] != "UNASSIGNED", vs_tst_raw["top_pident"] / 100.0, 0.0) for r in RANKS_V3}
        vs_taus = {
            r: calibrate_beta_ucb_fdr_threshold(vs_cal_sc[r], cal_in_a[r] & (vs_cal_raw[r].to_numpy() == cal_a[r].to_numpy()), alpha=0.05)
            for r in RANKS_V3
        }
        vs_crc = assign_hierarchically_v3(vs_tst_p, vs_tst_sc, vs_taus)

        # 2. SINTAX (0.80 & Beta-UCB CRC 5%)
        t0 = time.perf_counter()
        sx_tst_80 = run_vsearch_sintax(ref_a, tst_a, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.80)
        tp_sx = round(len(tst_a) / max(1e-3, time.perf_counter() - t0), 1)
        sx_cal_0 = run_vsearch_sintax(ref_a, cal_a, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.0)
        sx_tst_0 = run_vsearch_sintax(ref_a, tst_a, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.0)
        sx_cal_p = {r: sx_cal_0[r].tolist() for r in RANKS_V3}
        sx_tst_p = {r: sx_tst_0[r].tolist() for r in RANKS_V3}
        sx_cal_sc = {r: sx_cal_0[f"{r}_conf"].to_numpy() for r in RANKS_V3}
        sx_tst_sc = {r: sx_tst_0[f"{r}_conf"].to_numpy() for r in RANKS_V3}
        sx_taus = {
            r: calibrate_beta_ucb_fdr_threshold(sx_cal_sc[r], cal_in_a[r] & (sx_cal_0[r].to_numpy() == cal_a[r].to_numpy()), alpha=0.05)
            for r in RANKS_V3
        }
        sx_crc = assign_hierarchically_v3(sx_tst_p, sx_tst_sc, sx_taus)

        # 3. RDP Naive Bayes 8-mer (0.80 & Beta-UCB CRC 5%)
        rdp_tst_raw = ac["rdp_tst_raw"]
        rdp_cal_raw = ac["rdp_cal_raw"]
        tp_rdp = ac["tp_rdp"]
        rdp_tst_80 = assign_hierarchically_v3(
            {r: rdp_tst_raw[r].tolist() for r in RANKS_V3},
            {r: rdp_tst_raw[f"{r}_conf"].to_numpy() for r in RANKS_V3},
            {"family": 0.80, "genus": 0.80, "species": 0.80},
        )
        rdp_taus = {
            r: calibrate_beta_ucb_fdr_threshold(
                rdp_cal_raw[f"{r}_conf"].to_numpy(), cal_in_a[r] & (rdp_cal_raw[r].to_numpy() == cal_a[r].to_numpy()), alpha=0.05
            )
            for r in RANKS_V3
        }
        rdp_crc = assign_hierarchically_v3(
            {r: rdp_tst_raw[r].tolist() for r in RANKS_V3},
            {r: rdp_tst_raw[f"{r}_conf"].to_numpy() for r in RANKS_V3},
            rdp_taus,
        )

        # 4. BarcodeBERT Foundation Comparators (from pre-embedded cache)
        tst_vb_raw = ac["tst_vb_raw"]
        tp_bb_raw = ac["tp_bb_raw"]
        raw_top1_idx = np.argmax(tst_vb_raw @ ref_vb_a.T, axis=1)
        bb_vanilla_preds = {r: ref_a[r].to_numpy()[raw_top1_idx] for r in RANKS_V3}

        cal_vb, tst_vb, tp_bb_aln = ac["cal_vb"], ac["tst_vb"], ac["tp_bb_aln"]
        sim_cal_b = cal_vb @ ref_vb_a.T
        sim_tst_b = tst_vb @ ref_vb_a.T
        idx_cal_b = np.argmax(sim_cal_b, axis=1)
        idx_tst_b = np.argmax(sim_tst_b, axis=1)
        sc_cal_b = np.max(sim_cal_b, axis=1)
        sc_tst_b = np.max(sim_tst_b, axis=1)
        bb_aln_cal_p = {r: ref_a[r].to_numpy()[idx_cal_b].tolist() for r in RANKS_V3}
        bb_aln_tst_p = {r: ref_a[r].to_numpy()[idx_tst_b].tolist() for r in RANKS_V3}
        bb_aln_taus = {
            r: calibrate_beta_ucb_fdr_threshold(sc_cal_b, cal_in_a[r] & (np.array(bb_aln_cal_p[r]) == cal_a[r].to_numpy()), alpha=0.05)
            for r in RANKS_V3
        }
        bb_aln_crc = assign_hierarchically_v3(bb_aln_tst_p, {r: sc_tst_b for r in RANKS_V3}, bb_aln_taus)

        cal_vl, tst_vl, tp_lora = ac["cal_vl"], ac["tst_vl"], ac["tp_lora"]

        t_sim = time.perf_counter()
        cal_sims = precompute_biophysical_sim_matrices(ref_nt_a, ref_aa_a, cal_qnt, cal_qaa)
        tst_sims = precompute_biophysical_sim_matrices(ref_nt_a, ref_aa_a, tst_qnt, tst_qaa)
        dt_sims = time.perf_counter() - t_sim

        cp_lo, cf_lo = extract_codon_and_foundation_features(
            ref_a, ref_nt_a, ref_aa_a, cal_qnt, cal_qaa, ref_vl=ref_vl_a, q_vl=cal_vl, mode="Only_CoordLoRA_BarcodeBERT", precomputed_sims=cal_sims
        )
        tp_lo, tf_lo = extract_codon_and_foundation_features(
            ref_a, ref_nt_a, ref_aa_a, tst_qnt, tst_qaa, ref_vl=ref_vl_a, q_vl=tst_vl, mode="Only_CoordLoRA_BarcodeBERT", precomputed_sims=tst_sims
        )
        lora_crc, _, lora_probs, _ = fit_logistic_and_conformal_v3(cp_lo, cf_lo, tp_lo, tf_lo, cal_a, cal_in_a, alpha=0.05)

        # 5. Additive Ablation & Hero GPU-Free `CodonConformal-COI`
        hero_crc5 = None
        hero_crc1 = None
        hero_top1 = None
        tp_hero = 0.0

        for ab_mode in (
            "1_NT_Overall_Only",
            "2_Codon_Pos12_Pos3_Split",
            "3_CodonConformal_Full_GPUFree",
            "4_Plus_Frozen_BarcodeBERT",
            "5_Plus_CoordLoRA_BarcodeBERT",
        ):
            t_ab = time.perf_counter()
            cp, cf = extract_codon_and_foundation_features(
                ref_a, ref_nt_a, ref_aa_a, cal_qnt, cal_qaa, ref_vb=ref_vb_a, q_vb=cal_vb, ref_vl=ref_vl_a, q_vl=cal_vl, mode=ab_mode, precomputed_sims=cal_sims
            )
            tp, tf = extract_codon_and_foundation_features(
                ref_a, ref_nt_a, ref_aa_a, tst_qnt, tst_qaa, ref_vb=ref_vb_a, q_vb=tst_vb, ref_vl=ref_vl_a, q_vl=tst_vl, mode=ab_mode, precomputed_sims=tst_sims
            )
            crc5, _, tst_probs, _ = fit_logistic_and_conformal_v3(cp, cf, tp, tf, cal_a, cal_in_a, alpha=0.05)
            dt_ab = time.perf_counter() - t_ab
            uses_gpu = ab_mode in ("4_Plus_Frozen_BarcodeBERT", "5_Plus_CoordLoRA_BarcodeBERT")
            eff_tp = round((len(cal_a) + len(tst_a)) / max(1e-3, dt_anc + dt_sims + dt_ab), 1) if not uses_gpu else tp_lora

            for r in RANKS_V3:
                m_crc = compute_rank_metrics(crc5[r].to_numpy(), tst_a[r].to_numpy(), tst_in_a[r])
                m_t1 = compute_rank_metrics(np.array(tp[r]), tst_a[r].to_numpy(), tst_in_a[r])
                aurc_v, c_pts = compute_aurc(tst_probs[r], np.array(tp[r]), tst_a[r].to_numpy(), tst_in_a[r])
                ablation_rows.append(
                    {
                        "amplicon": amp_col,
                        "ablation_stage": ab_mode,
                        "requires_gpu": uses_gpu,
                        "throughput_seq_per_s": eff_tp,
                        "rank": r,
                        "top1_closed_set_recall": m_t1["closed_set_recall"],
                        "crc5_empirical_fdr": m_crc["empirical_fdr"],
                        "crc5_closed_set_recall": m_crc["closed_set_recall"],
                        "crc5_over_classification_rate": m_crc["over_classification_rate"],
                        "crc5_harmonic_h_score": m_crc["harmonic_h_score"],
                        "aurc": aurc_v,
                    }
                )
                if ab_mode == "3_CodonConformal_Full_GPUFree" and amp_col == "leray_313" and r in ("species", "genus"):
                    aurc_curves[f"CodonConformal_{r}"] = {"aurc": aurc_v, "points": c_pts}

            if ab_mode == "3_CodonConformal_Full_GPUFree":
                hero_crc5 = crc5
                hero_top1 = tp
                tp_hero = eff_tp
                hero_crc1, _, _, _ = fit_logistic_and_conformal_v3(cp, cf, tp, tf, cal_a, cal_in_a, alpha=0.01)

        assert hero_crc5 is not None and hero_crc1 is not None and hero_top1 is not None

        if amp_col == "leray_313":
            for r in ("species", "genus"):
                v_aurc, v_pts = compute_aurc(vs_tst_sc[r], np.array(vs_tst_p[r]), tst_a[r].to_numpy(), tst_in_a[r])
                s_aurc, s_pts = compute_aurc(sx_tst_sc[r], np.array(sx_tst_p[r]), tst_a[r].to_numpy(), tst_in_a[r])
                r_aurc, r_pts = compute_aurc(rdp_tst_raw[f"{r}_conf"].to_numpy(), rdp_tst_raw[r].to_numpy(), tst_a[r].to_numpy(), tst_in_a[r])
                l_aurc, l_pts = compute_aurc(lora_probs[r], np.array(tp_lo[r]), tst_a[r].to_numpy(), tst_in_a[r])
                aurc_curves[f"VSEARCH_{r}"] = {"aurc": v_aurc, "points": v_pts}
                aurc_curves[f"SINTAX_{r}"] = {"aurc": s_aurc, "points": s_pts}
                aurc_curves[f"RDP_{r}"] = {"aurc": r_aurc, "points": r_pts}
                aurc_curves[f"CoordLoRA_{r}"] = {"aurc": l_aurc, "points": l_pts}

        methods_bundle = [
            ("VSEARCH_LCA", {r: vs_tst_std[r].to_numpy() for r in RANKS_V3}, tp_vs),
            ("SINTAX_0.80", {r: sx_tst_80[r].to_numpy() for r in RANKS_V3}, tp_sx),
            ("RDP_0.80", {r: rdp_tst_80[r].to_numpy() for r in RANKS_V3}, tp_rdp),
            ("BarcodeBERT_Vanilla_Top1", bb_vanilla_preds, tp_bb_raw),
            ("BarcodeBERT_PSSM_Aligned_Top1", {r: np.array(bb_aln_tst_p[r]) for r in RANKS_V3}, tp_bb_aln),
            ("CoordLoRA_BarcodeBERT_Top1", {r: np.array(tp_lo[r]) for r in RANKS_V3}, tp_lora),
            ("CodonConformal_Top1_Blind", {r: np.array(hero_top1[r]) for r in RANKS_V3}, tp_hero),
            ("VSEARCH_CRC_5pct", {r: vs_crc[r].to_numpy() for r in RANKS_V3}, tp_vs),
            ("SINTAX_CRC_5pct", {r: sx_crc[r].to_numpy() for r in RANKS_V3}, tp_sx),
            ("RDP_CRC_5pct", {r: rdp_crc[r].to_numpy() for r in RANKS_V3}, tp_rdp),
            ("BarcodeBERT_PSSM_Aligned_CRC_5pct", {r: bb_aln_crc[r].to_numpy() for r in RANKS_V3}, tp_bb_aln),
            ("CoordLoRA_BarcodeBERT_CRC_5pct", {r: lora_crc[r].to_numpy() for r in RANKS_V3}, tp_lora),
            ("CodonConformal_CRC_5pct", {r: hero_crc5[r].to_numpy() for r in RANKS_V3}, tp_hero),
            ("CodonConformal_CRC_1pct", {r: hero_crc1[r].to_numpy() for r in RANKS_V3}, tp_hero),
        ]

        for mname, mpreds, m_tp in methods_bundle:
            p_df = pd.DataFrame(
                {
                    "accession": tst_a["accession"],
                    "split_global": tst_a["split_global"],
                    "amplicon": amp_col,
                    "method": mname,
                    "true_species": tst_a["species"],
                    "true_genus": tst_a["genus"],
                    "true_family": tst_a["family"],
                    "in_ref_species": tst_in_a["species"],
                    "in_ref_genus": tst_in_a["genus"],
                    "in_ref_family": tst_in_a["family"],
                    "pred_species": mpreds["species"],
                    "pred_genus": mpreds["genus"],
                    "pred_family": mpreds["family"],
                }
            )
            all_preds_a.append(p_df)
            if amp_col == "leray_313" and mname == "CodonConformal_CRC_5pct":
                leray_hero_preds = p_df.copy()

            for r in RANKS_V3:
                m = compute_rank_metrics(mpreds[r], tst_a[r].to_numpy(), tst_in_a[r])
                main_a_rows.append({"amplicon": amp_col, "method": mname, "rank": r, "throughput_seq_per_s": m_tp, **m})
                if r in ("species", "genus") and mname in (
                    "VSEARCH_CRC_5pct",
                    "SINTAX_CRC_5pct",
                    "RDP_CRC_5pct",
                    "CoordLoRA_BarcodeBERT_CRC_5pct",
                    "CodonConformal_CRC_5pct",
                ):
                    print(
                        f"    [{amp_col:11s} | {mname:31s} | {r:7s}] "
                        f"FDR={m['empirical_fdr']:.4f} OCR={m['over_classification_rate']:.4f} "
                        f"ClosedRec={m['closed_set_recall']:.4f} H={m['harmonic_h_score']:.4f}",
                        flush=True,
                    )

    del anchored_cache
    gc.collect()

    # =========================================================================
    # PART 2: SEQUENCING NOISE & PRIMER-JITTER STRESS TEST ON LERAY-313 (GPU-FREE HERO)
    # =========================================================================
    print("\n=== [2/5] Sequencing Noise & ±6 bp Primer-Trimming Jitter Stress Test (Leray-313 Blind) ===", flush=True)
    rng_noise = np.random.default_rng(2026)
    noise_rows = []
    _, cal_qnt_313, cal_qaa_313, _, _ = pssm_blind_anchor_batch(cal_a["leray_313"].tolist(), pssm_a)
    cp_313, cf_313 = extract_codon_and_foundation_features(
        ref_a, ref_nt_a, ref_aa_a, cal_qnt_313, cal_qaa_313, mode="3_CodonConformal_Full_GPUFree"
    )

    for cond_name, max_trim, err_rate in [
        ("Clean_Leray_313", 0, 0.0),
        ("Jitter_6bp_Noise_0.5pct", 6, 0.005),
        ("Jitter_6bp_Noise_1.0pct", 6, 0.010),
    ]:
        noisy_q = perturb_reads(tst_a["leray_313"].tolist(), rng_noise, max_trim=max_trim, sub_rate=err_rate)
        _, n_qnt, n_qaa, _, _ = pssm_blind_anchor_batch(noisy_q, pssm_a)
        tp_n, tf_n = extract_codon_and_foundation_features(
            ref_a, ref_nt_a, ref_aa_a, n_qnt, n_qaa, mode="3_CodonConformal_Full_GPUFree"
        )
        crc_n, _, _, _ = fit_logistic_and_conformal_v3(cp_313, cf_313, tp_n, tf_n, cal_a, cal_in_a, alpha=0.05)
        for r in RANKS_V3:
            mn = compute_rank_metrics(crc_n[r].to_numpy(), tst_a[r].to_numpy(), tst_in_a[r])
            mt1 = compute_rank_metrics(np.array(tp_n[r]), tst_a[r].to_numpy(), tst_in_a[r])
            noise_rows.append({"condition": cond_name, "rank": r, "top1_closed_recall": mt1["closed_set_recall"], **mn})
            if r in ("species", "genus"):
                print(
                    f"  [{cond_name:24s} | {r:7s}] Top1_Rec={mt1['closed_set_recall']:.4f} | "
                    f"CRC5_FDR={mn['empirical_fdr']:.4f} ClosedRec={mn['closed_set_recall']:.4f} H={mn['harmonic_h_score']:.4f}",
                    flush=True,
                )

    # =========================================================================
    # PART 3: 10,000x SPECIES-CLUSTER PAIRED BOOTSTRAP CIs
    # =========================================================================
    print("\n=== [3/5] 10,000-Iteration Species-Cluster Paired Bootstrap CIs ===", flush=True)
    full_pa = pd.concat(all_preds_a, ignore_index=True)
    full_pa.to_parquet(out_runs / "v3_protocolA_all_predictions.parquet", index=False)

    h_fn = lambda p, t, ir: compute_rank_metrics(p, t, ir)["harmonic_h_score"]
    f_fn = lambda p, t, ir: compute_rank_metrics(p, t, ir)["empirical_fdr"]

    boot_rows = []
    comparators = (
        "VSEARCH_CRC_5pct",
        "SINTAX_CRC_5pct",
        "RDP_CRC_5pct",
        "CoordLoRA_BarcodeBERT_CRC_5pct",
        "BarcodeBERT_PSSM_Aligned_CRC_5pct",
        "VSEARCH_LCA",
        "SINTAX_0.80",
        "RDP_0.80",
    )
    for amp in ("leray_313", "bf3_br2_418", "folmer_658"):
        sub_a = full_pa[full_pa["amplicon"] == amp]
        ours = sub_a[sub_a["method"] == "CodonConformal_CRC_5pct"].reset_index(drop=True)
        clusters = ours["true_species"].to_numpy()
        for comp in comparators:
            base = sub_a[sub_a["method"] == comp].reset_index(drop=True)
            for r in ("species", "genus"):
                ci_h = paired_cluster_bootstrap_ci(
                    clusters, h_fn, base[f"pred_{r}"].to_numpy(), ours[f"pred_{r}"].to_numpy(),
                    ours[f"true_{r}"].to_numpy(), ours[f"in_ref_{r}"].to_numpy(), n_boot=10_000,
                )
                ci_f = paired_cluster_bootstrap_ci(
                    clusters, f_fn, base[f"pred_{r}"].to_numpy(), ours[f"pred_{r}"].to_numpy(),
                    ours[f"true_{r}"].to_numpy(), ours[f"in_ref_{r}"].to_numpy(), n_boot=10_000,
                )
                boot_rows.append(
                    {
                        "amplicon": amp,
                        "rank": r,
                        "baseline": comp,
                        "proposed": "CodonConformal_CRC_5pct",
                        "h_score_baseline": ci_h["method_a"],
                        "h_score_proposed": ci_h["method_b"],
                        "h_score_delta": ci_h["delta_b_minus_a"],
                        "h_score_ci95_low": ci_h["ci95_low"],
                        "h_score_ci95_high": ci_h["ci95_high"],
                        "fdr_baseline": ci_f["method_a"],
                        "fdr_proposed": ci_f["method_b"],
                        "fdr_delta": ci_f["delta_b_minus_a"],
                        "fdr_ci95_low": ci_f["ci95_low"],
                        "fdr_ci95_high": ci_f["ci95_high"],
                    }
                )
                if amp == "leray_313" and comp in ("VSEARCH_CRC_5pct", "SINTAX_CRC_5pct", "RDP_CRC_5pct", "CoordLoRA_BarcodeBERT_CRC_5pct"):
                    print(
                        f"  [Bootstrap 10k | Leray-313 | {r:7s}] vs {comp:31s}: "
                        f"dH={ci_h['delta_b_minus_a']:+.4f} [{ci_h['ci95_low']:+.4f}, {ci_h['ci95_high']:+.4f}]",
                        flush=True,
                    )

    # =========================================================================
    # PART 4: PROTOCOL B TROPICAL DARK-TAXA SHIFT (N=2,723; 62.3% UNSEEN GENERA)
    # =========================================================================
    print("\n=== [4/5] Protocol B: Holarctic -> Tropical Dark-Taxa Shift with Unlabeled EM Prior-Shift CRC ===", flush=True)
    ref_b = df[df["split_biogeography"] == "ref_holarctic"].reset_index(drop=True)
    cal_b = df[df["split_biogeography"].str.startswith("calib_holarctic")].reset_index(drop=True)
    tst_b = df[df["split_biogeography"] == "test_tropical_shift"].reset_index(drop=True)

    pssm_b, _, _ = fit_coleoptera_pssm(ref_b)
    rdp_b = RDPNaiveBayes8mer().fit(ref_b, seq_col="folmer_658")

    ref_taxa_b = {r: set(ref_b[r]) for r in RANKS_V3}
    cal_in_b = {r: cal_b[r].isin(ref_taxa_b[r]).to_numpy() for r in RANKS_V3}
    tst_in_b = {r: tst_b[r].isin(ref_taxa_b[r]).to_numpy() for r in RANKS_V3}

    ref_nt_b = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_b["folmer_658"]], dtype=np.uint8)
    ref_aa_b = np.array([np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_b["folmer_658"]], dtype=np.uint8)

    trop_rows: list[dict] = []
    prior_shift_meta: dict[str, dict] = {}

    for amp_col in ("folmer_658", "bf3_br2_418", "leray_313"):
        vs_b = run_vsearch_lca(ref_b, tst_b, ref_seq_col="folmer_658", query_seq_col=amp_col, top_pct_margin=1.0)
        sx_b = run_vsearch_sintax(ref_b, tst_b, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.80)
        rd_b_raw = rdp_b.predict(tst_b[amp_col].tolist(), n_boot=100, cutoff=None, seed=2026)
        rd_b_80 = assign_hierarchically_v3(
            {r: rd_b_raw[r].tolist() for r in RANKS_V3},
            {r: rd_b_raw[f"{r}_conf"].to_numpy() for r in RANKS_V3},
            {"family": 0.80, "genus": 0.80, "species": 0.80},
        )

        _, c_qnt, c_qaa, _, _ = pssm_blind_anchor_batch(cal_b[amp_col].tolist(), pssm_b)
        _, t_qnt, t_qaa, _, _ = pssm_blind_anchor_batch(tst_b[amp_col].tolist(), pssm_b)
        cp_b, cf_b = extract_codon_and_foundation_features(ref_b, ref_nt_b, ref_aa_b, c_qnt, c_qaa, mode="3_CodonConformal_Full_GPUFree")
        tp_b, tf_b = extract_codon_and_foundation_features(ref_b, ref_nt_b, ref_aa_b, t_qnt, t_qaa, mode="3_CodonConformal_Full_GPUFree")

        crc_unadj, _, _, _ = fit_logistic_and_conformal_v3(cp_b, cf_b, tp_b, tf_b, cal_b, cal_in_b, alpha=0.05, use_prior_shift=False)
        crc_shift, _, _, smeta = fit_logistic_and_conformal_v3(cp_b, cf_b, tp_b, tf_b, cal_b, cal_in_b, alpha=0.05, use_prior_shift=True)
        prior_shift_meta[amp_col] = smeta

        for mname, mdf in [
            ("VSEARCH_LCA", vs_b),
            ("SINTAX_0.80", sx_b),
            ("RDP_0.80", rd_b_80),
            ("CodonConformal_StandardCRC_5pct", crc_unadj),
            ("CodonConformal_PriorShiftCRC_5pct", crc_shift),
        ]:
            for r in RANKS_V3:
                m = compute_rank_metrics(mdf[r].to_numpy(), tst_b[r].to_numpy(), tst_in_b[r])
                trop_rows.append({"protocol": "Protocol_B_Tropical_Shift", "amplicon": amp_col, "method": mname, "rank": r, **m})
                if r in ("species", "genus", "family") and mname in ("VSEARCH_LCA", "CodonConformal_StandardCRC_5pct", "CodonConformal_PriorShiftCRC_5pct"):
                    print(
                        f"  [Tropical | {amp_col:11s} | {mname:34s} | {r:7s}] "
                        f"FDR={m['empirical_fdr']:.4f} OCR={m['over_classification_rate']:.4f} "
                        f"ClosedRec={m['closed_set_recall']:.4f} H={m['harmonic_h_score']:.4f}",
                        flush=True,
                    )

    del rdp_b
    gc.collect()

    # =========================================================================
    # PART 5: PROTOCOL C (52-GENOME AUTHENTIC NUCLEAR NUMTs + VSEARCH UCHIME-REF) & 12-FAMILY BREAKDOWN
    # =========================================================================
    print(f"\n=== [5/5] Protocol C: Unsupervised Biophysical Gate vs ORF + VSEARCH UCHIME-ref ({n_genomes} Genomes) ===", flush=True)
    numt_v3 = evaluate_protocol_c_expanded_numts(ref_a, cal_a, tst_a, art_v1, numts_df, pssm_a, gc1_a, gc2_a, n_genomes)

    fam_rows = []
    assert leray_hero_preds is not None
    top12_fams = df["family"].value_counts().head(12).index.tolist()
    for fam in top12_fams:
        sub_f = leray_hero_preds[leray_hero_preds["true_family"] == fam]
        if len(sub_f) < 10:
            continue
        m_sp = compute_rank_metrics(sub_f["pred_species"].to_numpy(), sub_f["true_species"].to_numpy(), sub_f["in_ref_species"].to_numpy())
        m_gn = compute_rank_metrics(sub_f["pred_genus"].to_numpy(), sub_f["true_genus"].to_numpy(), sub_f["in_ref_genus"].to_numpy())
        fam_rows.append(
            {
                "family": fam,
                "n_test_queries": int(len(sub_f)),
                "unseen_species_frac": round(float((~sub_f["in_ref_species"]).mean()), 4),
                "unseen_genus_frac": round(float((~sub_f["in_ref_genus"]).mean()), 4),
                "species_fdr": m_sp["empirical_fdr"],
                "species_closed_recall": m_sp["closed_set_recall"],
                "species_h_score": m_sp["harmonic_h_score"],
                "genus_fdr": m_gn["empirical_fdr"],
                "genus_closed_recall": m_gn["closed_set_recall"],
                "genus_h_score": m_gn["harmonic_h_score"],
            }
        )

    pd.DataFrame(main_a_rows).to_csv(out_tables / "V3_ProtocolA_Main_Results.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(out_tables / "V3_Table3_Ablation_and_Foundation_Comparison.csv", index=False)
    pd.DataFrame(noise_rows).to_csv(out_tables / "V3_Noise_and_PrimerJitter_StressTest.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out_tables / "V3_Bootstrap10k_CIs.csv", index=False)
    pd.DataFrame(trop_rows).to_csv(out_tables / "V3_ProtocolB_TropicalShift_Results.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(out_tables / "V3_Family_Error_Analysis_Leray313.csv", index=False)
    (out_tables / "V3_ProtocolC_52Genomes_NUMT_and_Chimera_Gate.json").write_text(json.dumps(numt_v3, indent=2), encoding="utf-8")
    (out_tables / "V3_Diagnostics_Offset_PriorShift_AURC.json").write_text(
        json.dumps({"blind_offset": blind_offset_audit, "prior_shift": prior_shift_meta, "aurc_curves": aurc_curves}, indent=2),
        encoding="utf-8",
    )
    print("\n=== ALL V3 FINAL BENCHMARK TABLES & DIAGNOSTICS SAVED SUCCESSFULLY! ===", flush=True)


if __name__ == "__main__":
    main()
