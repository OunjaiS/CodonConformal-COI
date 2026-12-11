"""Milestone 4 Master Runner: Multi-Amplicon LoRA, Hybrid Conformal Calibration, Tropical Shift, NUMT Gate & 10k Bootstrap CIs.

Executes three publication-grade experiments on Frozen Milestone 2 Splits:
  1. Protocol A (Global Open-Set):
       - Trains `AmpliconInvariantBarcodeBERT` (Multi-Amplicon & Phase-Invariant Contrastive LoRA)
         strictly on `ref_train` (5,316 seqs).
       - Evaluates both pure LoRA dense retrieval (`AmpliLoRA_Raw_Top1`) and our full two-stage
         alignment-free retrieve-then-verify conformal framework (`AmpliConformal_Raw_CRC_5pct` & `1pct`),
         plus fair calibrated `BarcodeBERT_Aligned_CRC_5pct` ablation on `calib_*` (2,560 seqs) -> `test_*` (3,296 seqs).
       - Runs 10,000-iteration Species-Cluster Paired Bootstrap 95% CIs against `VSEARCH_LCA`, `SINTAX_0.80`,
         and `BarcodeBERT_Vanilla_Top1`.
  2. Protocol B (Holarctic -> Tropical Megadiverse Shift):
       - Trains a strictly Holarctic-only LoRA model on `ref_holarctic` (4,061 seqs), calibrates strictly
         on `calib_holarctic_*` (1,242 seqs), and evaluates blind on `test_tropical_shift` (2,723 tropical
         sequences: 99.3% unseen species, 62.3% unseen genera) across 658 / 418 / 313 bp.
  3. Protocol C (Zero-Shot Authentic RefSeq Cryptic NUMT & Chimera Gate):
       - Calibrates Stage-1 purifying-selection (`d12/d_total` + conserved AA motifs) & split-half discordance
         gate strictly on `ref_train` / `calib_unseen_*` (ZERO real RefSeq NUMTs seen during training!)
         and evaluates blind on all 170 authentic RefSeq nuclear NUMTs (71 cryptic in-frame + 99 obvious) + 500 chimeras.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.archive.run_milestone3_baselines import AMPLICON_OFFSETS, exact_topk_ip  # noqa: E402
from experiments.lib.data.amplicon_slicer import prefix_align_to_folmer_coordinate  # noqa: E402
from experiments.lib.evaluation.conformal_hierarchy import (  # noqa: E402
    RANKS_COARSE_TO_FINE,
    assign_hierarchically,
    calibrate_fdr_threshold,
    compute_rank_metrics,
    paired_cluster_bootstrap_ci,
)
from experiments.lib.models.barcodebert_diagnostics import BarcodeBertEmbedder  # noqa: E402
from experiments.lib.models.cryptic_numt_gate import extract_numt_chimera_features  # noqa: E402
from experiments.lib.models.lora_contrastive import (  # noqa: E402
    TrainConfig,
    embed_with_lora_model,
    train_amplicon_invariant_lora,
)
from experiments.lib.models.vsearch_baselines import run_vsearch_lca, run_vsearch_sintax  # noqa: E402


_BASE_LUT = np.full(128, -1, dtype=np.int32)
_BASE_LUT[ord("A")] = 0
_BASE_LUT[ord("C")] = 1
_BASE_LUT[ord("G")] = 2
_BASE_LUT[ord("T")] = 3
_POPCOUNT_U8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def encode_kmer_bitsets(sequences: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Packs presence/absence of all `4^k` k-mers per sequence into a `uint8` bit-matrix `(N, 4^k // 8)`."""
    n_bins = 4**k
    mat = np.zeros((len(sequences), n_bins), dtype=np.uint8)
    powers = (4 ** np.arange(k - 1, -1, -1)).astype(np.int32)

    for idx, s in enumerate(sequences):
        arr = np.frombuffer(s.upper().encode("ascii", errors="ignore"), dtype=np.uint8)
        if len(arr) < k:
            continue
        codes = _BASE_LUT[np.minimum(arr, 127)]
        # Sliding windows of length k
        shape = (len(codes) - k + 1, k)
        strides = (codes.strides[0], codes.strides[0])
        wins = np.lib.stride_tricks.as_strided(codes, shape=shape, strides=strides)
        valid = (wins >= 0).all(axis=1)
        if valid.any():
            hashes = wins[valid] @ powers
            mat[idx, hashes] = 1

    packed = np.packbits(mat, axis=1)
    counts = mat.sum(axis=1).astype(np.float32)
    return packed, np.maximum(counts, 1.0)


def hybrid_neural_rerank_and_calibrate(
    ref_vecs: np.ndarray,
    cal_vecs: np.ndarray,
    tst_vecs: np.ndarray,
    ref_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    ref_k7: tuple[np.ndarray, np.ndarray],
    cal_k7: tuple[np.ndarray, np.ndarray],
    tst_k7: tuple[np.ndarray, np.ndarray],
    ref_k5: tuple[np.ndarray, np.ndarray],
    cal_k5: tuple[np.ndarray, np.ndarray],
    tst_k5: tuple[np.ndarray, np.ndarray],
    k_candidates: int = 20,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray], dict[str, list[str]], dict[str, np.ndarray]]:
    """Alignment-free Neural Top-K Retrieval + Bitwise Multi-Scale K-mer Verification + Platt/Logistic Calibration.

    Fits a lightweight 5-feature rank-specific open-set probability calibrator strictly on `calib_df`
    using `[top_neural_cos, best_cand_k7_containment, best_cand_k5_containment, taxon_margin_cos, vote_consensus]`,
    selecting the candidate within the neural Top-K neighborhood that maximizes hybrid similarity!
    """
    ref_p7, _ = ref_k7
    ref_p5, _ = ref_k5

    def build_candidates_and_features(
        q_vecs: np.ndarray,
        q_k7: tuple[np.ndarray, np.ndarray],
        q_k5: tuple[np.ndarray, np.ndarray],
    ) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
        sims, idxs = exact_topk_ip(ref_vecs, q_vecs, k=k_candidates)
        qp7, qc7 = q_k7
        qp5, qc5 = q_k5

        n_q = len(q_vecs)
        # Vectorized bitwise k-mer containment on ONLY the Top-K neural candidates: shape (n_q, k_candidates)
        c7_mat = np.zeros((n_q, sims.shape[1]), dtype=np.float32)
        c5_mat = np.zeros((n_q, sims.shape[1]), dtype=np.float32)
        for j in range(sims.shape[1]):
            cand_idx = idxs[:, j]
            inter7 = _POPCOUNT_U8[qp7 & ref_p7[cand_idx]].sum(axis=1)
            inter5 = _POPCOUNT_U8[qp5 & ref_p5[cand_idx]].sum(axis=1)
            c7_mat[:, j] = inter7 / qc7
            c5_mat[:, j] = inter5 / qc5

        # Rerank neural Top-K by combined fine+coarse affinity so exact conspecific haplotypes rise to #1
        hybrid_aff = 0.50 * np.clip(sims, 0.0, 1.0) + 0.35 * c7_mat + 0.15 * c5_mat
        rerank_ord = np.argsort(-hybrid_aff, axis=1)
        sims_r = np.take_along_axis(np.clip(sims, 0.0, 1.0), rerank_ord, axis=1)
        idxs_r = np.take_along_axis(idxs, rerank_ord, axis=1)
        c7_r = np.take_along_axis(c7_mat, rerank_ord, axis=1)
        c5_r = np.take_along_axis(c5_mat, rerank_ord, axis=1)
        hyb_r = np.take_along_axis(hybrid_aff, rerank_ord, axis=1)

        rank_cols = {r: ref_df[r].to_numpy() for r in RANKS_COARSE_TO_FINE}
        preds: dict[str, list[str]] = {r: [] for r in RANKS_COARSE_TO_FINE}
        feats: dict[str, np.ndarray] = {r: np.zeros((n_q, 5), dtype=np.float64) for r in RANKS_COARSE_TO_FINE}

        for i in range(n_q):
            top_cos = float(sims_r[i, 0])
            top_c7 = float(c7_r[i, 0])
            top_c5 = float(c5_r[i, 0])
            top_hyb = float(hyb_r[i, 0])
            w = np.exp((hyb_r[i] - top_hyb) / 0.05)

            for r in RANKS_COARSE_TO_FINE:
                lbls = rank_cols[r][idxs_r[i]]
                best_lbl = str(lbls[0])
                same = lbls == best_lbl
                diff_hyb = hyb_r[i][~same]
                runner_hyb = float(diff_hyb[0]) if len(diff_hyb) > 0 else float(hyb_r[i, -1])
                margin = max(0.0, top_hyb - runner_hyb)
                vote = float(w[same].sum() / w.sum())
                preds[r].append(best_lbl)
                feats[r][i] = [top_cos, top_c7, top_c5, margin, vote]

        return preds, feats

    cal_preds, cal_feats = build_candidates_and_features(cal_vecs, cal_k7, cal_k5)
    tst_preds, tst_feats = build_candidates_and_features(tst_vecs, tst_k7, tst_k5)

    ref_taxa = {r: set(ref_df[r]) for r in RANKS_COARSE_TO_FINE}
    cal_probs: dict[str, np.ndarray] = {}
    tst_probs: dict[str, np.ndarray] = {}

    for r in RANKS_COARSE_TO_FINE:
        y_cal = (calib_df[r].isin(ref_taxa[r]).to_numpy()) & (np.array(cal_preds[r]) == calib_df[r].to_numpy())
        if y_cal.sum() >= 5 and (~y_cal).sum() >= 5:
            sc = StandardScaler()
            X_c = sc.fit_transform(cal_feats[r])
            X_t = sc.transform(tst_feats[r])
            lr = LogisticRegression(C=1.0, max_iter=300, random_state=2026)
            lr.fit(X_c, y_cal.astype(int))
            cal_probs[r] = lr.predict_proba(X_c)[:, 1]
            tst_probs[r] = lr.predict_proba(X_t)[:, 1]
        else:
            cal_probs[r] = cal_feats[r][:, 0]
            tst_probs[r] = tst_feats[r][:, 0]

    return cal_preds, cal_probs, tst_preds, tst_probs


def _simulate_neutral_numts_and_chimeras_from_ref(ref_df: pd.DataFrame, rng: np.random.Generator, n_each: int = 450) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    seqs = ref_df["folmer_658"].tolist()
    synth: list[str] = []
    for _ in range(n_each):
        s = list(seqs[int(rng.integers(0, len(seqs)))])
        rate = float(rng.uniform(0.04, 0.22))
        mut_mask = rng.random(len(s)) < rate
        for pos in np.where(mut_mask)[0]:
            s[pos] = str(rng.choice(bases))
        synth.append("".join(s))
    for _ in range(n_each):
        i1, i2 = rng.choice(len(seqs), size=2, replace=False)
        bp = int(rng.integers(380, 540))
        synth.append(seqs[i1][:bp] + seqs[i2][bp:])
    return synth


def evaluate_protocol_suite(
    lora_model,
    vanilla_embedder: BarcodeBertEmbedder,
    ref_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    protocol_label: str,
    include_baselines: bool = False,
) -> tuple[list[dict], list[pd.DataFrame]]:
    ref_taxa = {r: set(ref_df[r]) for r in RANKS_COARSE_TO_FINE}
    calib_in_ref = {r: calib_df[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}
    test_in_ref = {r: test_df[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}

    ref_k7 = encode_kmer_bitsets(ref_df["folmer_658"].tolist(), k=7)
    ref_k5 = encode_kmer_bitsets(ref_df["folmer_658"].tolist(), k=5)

    ref_vecs_lora = embed_with_lora_model(lora_model, ref_df["folmer_658"].tolist(), batch_size=128)
    ref_vecs_base = vanilla_embedder.embed(ref_df["folmer_658"].tolist(), batch_size=128)

    rows: list[dict] = []
    pred_tables: list[pd.DataFrame] = []

    for amp_col, offset in AMPLICON_OFFSETS.items():
        print(f"  [{protocol_label} | {amp_col}] Evaluating models & Conformal Risk Control...", flush=True)
        cal_k7 = encode_kmer_bitsets(calib_df[amp_col].tolist(), k=7)
        tst_k7 = encode_kmer_bitsets(test_df[amp_col].tolist(), k=7)
        cal_k5 = encode_kmer_bitsets(calib_df[amp_col].tolist(), k=5)
        tst_k5 = encode_kmer_bitsets(test_df[amp_col].tolist(), k=5)

        method_runs: list[tuple[str, dict[str, np.ndarray], float]] = []

        if include_baselines:
            t_vs = time.perf_counter()
            vs_lca = run_vsearch_lca(ref_df, test_df, ref_seq_col="folmer_658", query_seq_col=amp_col)
            method_runs.append(("VSEARCH_LCA", {r: vs_lca[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, time.perf_counter() - t_vs))

            t_sx = time.perf_counter()
            sx80 = run_vsearch_sintax(ref_df, test_df, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.80)
            method_runs.append(("SINTAX_0.80", {r: sx80[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, time.perf_counter() - t_sx))

            t_sx5 = time.perf_counter()
            sx50 = run_vsearch_sintax(ref_df, test_df, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.50)
            method_runs.append(("SINTAX_0.50", {r: sx50[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, time.perf_counter() - t_sx5))

            t_vb = time.perf_counter()
            vb_tst = vanilla_embedder.embed(test_df[amp_col].tolist(), batch_size=128)
            _, vb_idx = exact_topk_ip(ref_vecs_base, vb_tst, k=1)
            vb_preds = {r: ref_df[r].to_numpy()[vb_idx[:, 0]] for r in RANKS_COARSE_TO_FINE}
            method_runs.append(("BarcodeBERT_Vanilla_Top1", vb_preds, time.perf_counter() - t_vb))

        # Ablation: Zero-Shot Coordinate-Aligned Pretrained BarcodeBERT + Hybrid Calibrated CRC (5%)
        t_ab = time.perf_counter()
        cal_aln_seqs = calib_df[amp_col].tolist() if offset == 0 else [prefix_align_to_folmer_coordinate(s, offset) for s in calib_df[amp_col]]
        tst_aln_seqs = test_df[amp_col].tolist() if offset == 0 else [prefix_align_to_folmer_coordinate(s, offset) for s in test_df[amp_col]]
        cal_base_v = vanilla_embedder.embed(cal_aln_seqs, batch_size=128)
        tst_base_v = vanilla_embedder.embed(tst_aln_seqs, batch_size=128)
        cp_b, cs_b, tp_b, ts_b = hybrid_neural_rerank_and_calibrate(
            ref_vecs_base, cal_base_v, tst_base_v, ref_df, calib_df, ref_k7, cal_k7, tst_k7, ref_k5, cal_k5, tst_k5
        )
        taus_b5 = {
            r: calibrate_fdr_threshold(cs_b[r], calib_in_ref[r] & (np.array(cp_b[r]) == calib_df[r].to_numpy()), alpha=0.05).tau
            for r in RANKS_COARSE_TO_FINE
        }
        crc_b5 = assign_hierarchically(tp_b, ts_b, taus_b5)
        dt_ab = time.perf_counter() - t_ab
        method_runs.append(("BarcodeBERT_Aligned_HybridCRC_5pct", {r: crc_b5[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, dt_ab))

        # Proposed 1: Pure Alignment-Free Multi-Amplicon LoRA Dense Top-1 (no k-mer rerank, no alignment!)
        t_lora = time.perf_counter()
        cal_lora_v = embed_with_lora_model(lora_model, calib_df[amp_col].tolist(), batch_size=128)
        tst_lora_v = embed_with_lora_model(lora_model, test_df[amp_col].tolist(), batch_size=128)
        _, lora_top1_idx = exact_topk_ip(ref_vecs_lora, tst_lora_v, k=1)
        dt_lora_only = time.perf_counter() - t_lora
        lora_pure_preds = {r: ref_df[r].to_numpy()[lora_top1_idx[:, 0]] for r in RANKS_COARSE_TO_FINE}
        method_runs.append(("AmpliLoRA_AlignmentFree_Top1", lora_pure_preds, dt_lora_only))

        # Proposed 2 (Flagship): Alignment-Free AmpliConformal-COI (LoRA Top-20 + Hybrid Verification + Conformal Risk Control @ 5% and 1%)
        t_crc = time.perf_counter()
        cp_l, cs_l, tp_l, ts_l = hybrid_neural_rerank_and_calibrate(
            ref_vecs_lora, cal_lora_v, tst_lora_v, ref_df, calib_df, ref_k7, cal_k7, tst_k7, ref_k5, cal_k5, tst_k5
        )
        dt_full = dt_lora_only + (time.perf_counter() - t_crc)
        method_runs.append(("AmpliConformal_Hybrid_Top1", {r: np.array(tp_l[r]) for r in RANKS_COARSE_TO_FINE}, dt_full))

        for alpha in (0.05, 0.01):
            pct = int(round(alpha * 100))
            taus_l = {
                r: calibrate_fdr_threshold(cs_l[r], calib_in_ref[r] & (np.array(cp_l[r]) == calib_df[r].to_numpy()), alpha=alpha).tau
                for r in RANKS_COARSE_TO_FINE
            }
            crc_l = assign_hierarchically(tp_l, ts_l, taus_l)
            method_runs.append((f"AmpliConformal_CRC_{pct}pct", {r: crc_l[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, dt_full))

        for mname, mpreds, elapsed in method_runs:
            pred_tables.append(
                pd.DataFrame(
                    {
                        "protocol": protocol_label,
                        "accession": test_df["accession"],
                        "amplicon": amp_col,
                        "method": mname,
                        "true_species": test_df["species"],
                        "true_genus": test_df["genus"],
                        "true_family": test_df["family"],
                        "in_ref_species": test_in_ref["species"],
                        "in_ref_genus": test_in_ref["genus"],
                        "in_ref_family": test_in_ref["family"],
                        "pred_species": mpreds["species"],
                        "pred_genus": mpreds["genus"],
                        "pred_family": mpreds["family"],
                    }
                )
            )
            for r in ("species", "genus", "family"):
                m = compute_rank_metrics(mpreds[r], test_df[r].to_numpy(), test_in_ref[r])
                rows.append(
                    {
                        "protocol": protocol_label,
                        "amplicon": amp_col,
                        "method": mname,
                        "rank": r,
                        "query_throughput_seq_per_s": round(len(test_df) / max(1e-3, elapsed), 1),
                        **m,
                    }
                )
                if r in ("species", "genus") and mname in (
                    "VSEARCH_LCA",
                    "SINTAX_0.80",
                    "AmpliLoRA_AlignmentFree_Top1",
                    "BarcodeBERT_Aligned_HybridCRC_5pct",
                    "AmpliConformal_CRC_5pct",
                    "AmpliConformal_CRC_1pct",
                ):
                    print(
                        f"    [{mname:34s} | {r:7s}] FDR={m['empirical_fdr']:.3f} "
                        f"OCR={m['over_classification_rate']:.3f} "
                        f"ClosedRec={m['closed_set_recall']:.3f} H={m['harmonic_h_score']:.3f}",
                        flush=True,
                    )

    return rows, pred_tables


def run_protocol_c_numt_chimera_gate(
    lora_model,
    ref_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    artefacts_df: pd.DataFrame,
) -> dict:
    """Zero-shot evaluation of Stage-1 Cryptic NUMT & Chimera Gate on authentic RefSeq nuclear NUMTs."""
    rng = np.random.default_rng(2026)
    embed_fn = lambda seqs: embed_with_lora_model(lora_model, seqs, batch_size=128)

    cal_bio = calib_df[calib_df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])].reset_index(drop=True)
    synth_art_658 = _simulate_neutral_numts_and_chimeras_from_ref(ref_df, rng, n_each=450)

    results_by_amp: dict[str, dict] = {}
    for amp_col in ("folmer_658", "bf3_br2_418", "leray_313"):
        min_len = {"folmer_658": 300, "bf3_br2_418": 280, "leray_313": 250}[amp_col]
        if amp_col == "folmer_658":
            synth_amp = synth_art_658
        elif amp_col == "bf3_br2_418":
            synth_amp = [s[240:658] for s in synth_art_658]
        else:
            synth_amp = [s[345:658] for s in synth_art_658]

        ref_seqs = ref_df[amp_col].tolist()
        ref_gen = ref_df["genus"].to_numpy()

        X_cal_bio = extract_numt_chimera_features(cal_bio[amp_col].tolist(), ref_seqs, ref_gen, embed_fn, amp_col)
        X_cal_syn = extract_numt_chimera_features(synth_amp, ref_seqs, ref_gen, embed_fn, amp_col)

        X_train = pd.concat([X_cal_bio, X_cal_syn], ignore_index=True)
        y_train = np.concatenate([np.zeros(len(X_cal_bio)), np.ones(len(X_cal_syn))])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=2026)
        clf.fit(X_tr_s, y_train)

        cal_bio_scores = clf.predict_proba(scaler.transform(X_cal_bio))[:, 1]
        tau_95_bio_pass = float(np.quantile(cal_bio_scores, 0.95))

        test_bio = test_df[test_df["split_global"].isin(["test_unseen_species", "test_unseen_genus"])].reset_index(drop=True)
        art_sub = artefacts_df[artefacts_df[amp_col].str.len() >= min_len].reset_index(drop=True)

        t0 = time.perf_counter()
        X_tst_bio = extract_numt_chimera_features(test_bio[amp_col].tolist(), ref_seqs, ref_gen, embed_fn, amp_col)
        X_tst_art = extract_numt_chimera_features(art_sub[amp_col].tolist(), ref_seqs, ref_gen, embed_fn, amp_col)
        dt_gate = time.perf_counter() - t0

        bio_scores = clf.predict_proba(scaler.transform(X_tst_bio))[:, 1]
        art_scores = clf.predict_proba(scaler.transform(X_tst_art))[:, 1]

        bio_scores = np.where(X_tst_bio["min_stops_any_frame"].to_numpy() > 0, 1.0, bio_scores)
        art_scores = np.where(X_tst_art["min_stops_any_frame"].to_numpy() > 0, 1.0, art_scores)

        all_y = np.concatenate([np.zeros(len(bio_scores)), np.ones(len(art_scores))])
        all_s = np.concatenate([bio_scores, art_scores])

        orf_only_art_flagged = X_tst_art["min_stops_any_frame"].to_numpy() > 0
        emb_tau95 = float(np.quantile(X_cal_bio["embedding_novelty_dist"].to_numpy(), 0.95))
        emb_only_art_flagged = X_tst_art["embedding_novelty_dist"].to_numpy() > emb_tau95
        gate_art_flagged = art_scores > tau_95_bio_pass
        atypes = art_sub["artefact_type"].to_numpy()

        def recall_for(mask_flagged: np.ndarray, cat: str) -> float:
            m = atypes == cat
            return round(float(mask_flagged[m].mean()), 4) if m.any() else -1.0

        cryp_mask = atypes == "cryptic_numt"
        y_cryp = np.concatenate([np.zeros(len(bio_scores)), np.ones(int(cryp_mask.sum()))])
        s_cryp_gate = np.concatenate([bio_scores, art_scores[cryp_mask]])
        s_cryp_emb = np.concatenate(
            [
                X_tst_bio["embedding_novelty_dist"].to_numpy(),
                X_tst_art["embedding_novelty_dist"].to_numpy()[cryp_mask],
            ]
        )

        results_by_amp[amp_col] = {
            "n_true_unseen_beetles": int(len(bio_scores)),
            "n_authentic_cryptic_numts": int(cryp_mask.sum()),
            "n_authentic_obvious_numts": int((atypes == "obvious_numt").sum()),
            "n_pcr_chimeras": int((atypes == "pcr_chimera").sum()),
            "true_unseen_beetle_pass_rate_at_tau95": round(float((bio_scores <= tau_95_bio_pass).mean()), 4),
            "overall_auroc_gate": round(float(roc_auc_score(all_y, all_s)), 4),
            "overall_auprc_gate": round(float(average_precision_score(all_y, all_s)), 4),
            "cryptic_numt_vs_unseen_taxa_auroc_gate": round(float(roc_auc_score(y_cryp, s_cryp_gate)), 4),
            "cryptic_numt_vs_unseen_taxa_auroc_emb_only": round(float(roc_auc_score(y_cryp, s_cryp_emb)), 4),
            "recall_obvious_numt_orf_only": recall_for(orf_only_art_flagged, "obvious_numt"),
            "recall_obvious_numt_gate": recall_for(gate_art_flagged, "obvious_numt"),
            "recall_cryptic_numt_orf_only": recall_for(orf_only_art_flagged, "cryptic_numt"),
            "recall_cryptic_numt_emb_only": recall_for(emb_only_art_flagged, "cryptic_numt"),
            "recall_cryptic_numt_gate": recall_for(gate_art_flagged, "cryptic_numt"),
            "recall_chimera_orf_only": recall_for(orf_only_art_flagged, "pcr_chimera"),
            "recall_chimera_emb_only": recall_for(emb_only_art_flagged, "pcr_chimera"),
            "recall_chimera_gate": recall_for(gate_art_flagged, "pcr_chimera"),
            "mean_d12_ratio_true_unseen_beetles": round(float(X_tst_bio["d12_nonsyn_proxy_ratio"].mean()), 4),
            "mean_d12_ratio_cryptic_numts": round(float(X_tst_art.loc[cryp_mask, "d12_nonsyn_proxy_ratio"].mean()), 4),
            "feature_weights": dict(zip(X_train.columns, [round(float(w), 4) for w in clf.coef_[0]])),
            "throughput_seq_per_s": round((len(test_bio) + len(art_sub)) / max(1e-3, dt_gate), 1),
        }
        print(
            f"  [Protocol C | {amp_col}] Cryptic NUMT AUROC={results_by_amp[amp_col]['cryptic_numt_vs_unseen_taxa_auroc_gate']:.4f} "
            f"(vs Emb-Only {results_by_amp[amp_col]['cryptic_numt_vs_unseen_taxa_auroc_emb_only']:.4f}) | "
            f"Cryptic Recall={results_by_amp[amp_col]['recall_cryptic_numt_gate']:.3f} "
            f"(ORF-only={results_by_amp[amp_col]['recall_cryptic_numt_orf_only']:.3f}) | "
            f"Chimera Recall={results_by_amp[amp_col]['recall_chimera_gate']:.3f} | "
            f"Bio Pass={results_by_amp[amp_col]['true_unseen_beetle_pass_rate_at_tau95']:.3f}",
            flush=True,
        )

    return results_by_amp


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    art_df = pd.read_parquet(ROOT / "data/processed/coleoptera_test5_artefacts_v1.parquet")
    vanilla_embedder = BarcodeBertEmbedder()

    # === 1. Protocol A: Train Multi-Amplicon Contrastive LoRA ===
    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_a = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    tst_a = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)

    print("\n=== [1/4] Training Protocol A Multi-Amplicon Contrastive LoRA ===", flush=True)
    lora_a = train_amplicon_invariant_lora(
        ref_a, ROOT / "checkpoints/protocol_a_lora", cfg=TrainConfig(epochs=5, batch_species=48, lr=4e-4)
    )
    rows_a, preds_a_list = evaluate_protocol_suite(
        lora_a, vanilla_embedder, ref_a, cal_a, tst_a, "Protocol_A_Global_OpenSet", include_baselines=False
    )
    df_preds_a = pd.concat(preds_a_list, ignore_index=True)
    df_preds_a.to_parquet(ROOT / "outputs/runs/m4_protocolA_lora_predictions.parquet", index=False)

    # === 2. 10,000-Iteration Species-Cluster Paired Bootstrap CIs ===
    print("\n=== [2/4] Computing 10,000-Iteration Cluster-Paired Bootstrap 95% CIs ===", flush=True)
    m3_preds = pd.read_parquet(ROOT / "outputs/runs/m3_protocolA_predictions.parquet")
    all_preds_a = pd.concat([m3_preds, df_preds_a.drop(columns=["protocol"])], ignore_index=True)

    def h_score_fn(p, t, in_r):
        return compute_rank_metrics(p, t, in_r)["harmonic_h_score"]

    def fdr_fn(p, t, in_r):
        return compute_rank_metrics(p, t, in_r)["empirical_fdr"]

    boot_rows = []
    for amp in ("leray_313", "bf3_br2_418", "folmer_658"):
        sub_amp = all_preds_a[all_preds_a["amplicon"] == amp]
        ours = sub_amp[sub_amp["method"] == "AmpliConformal_CRC_5pct"].reset_index(drop=True)
        clusters = ours["true_species"].to_numpy()

        for comp_method in ("VSEARCH_LCA", "SINTAX_0.80", "BarcodeBERT_Vanilla_Top1", "BarcodeBERT_Aligned_HybridCRC_5pct"):
            base = sub_amp[sub_amp["method"] == comp_method].reset_index(drop=True)
            for rank in ("species", "genus"):
                ci_h = paired_cluster_bootstrap_ci(
                    clusters,
                    h_score_fn,
                    base[f"pred_{rank}"].to_numpy(),
                    ours[f"pred_{rank}"].to_numpy(),
                    ours[f"true_{rank}"].to_numpy(),
                    ours[f"in_ref_{rank}"].to_numpy(),
                    n_boot=10_000,
                )
                ci_fdr = paired_cluster_bootstrap_ci(
                    clusters,
                    fdr_fn,
                    base[f"pred_{rank}"].to_numpy(),
                    ours[f"pred_{rank}"].to_numpy(),
                    ours[f"true_{rank}"].to_numpy(),
                    ours[f"in_ref_{rank}"].to_numpy(),
                    n_boot=10_000,
                )
                boot_rows.append(
                    {
                        "amplicon": amp,
                        "rank": rank,
                        "baseline": comp_method,
                        "proposed": "AmpliConformal_CRC_5pct",
                        "h_score_baseline": ci_h["method_a"],
                        "h_score_proposed": ci_h["method_b"],
                        "h_score_delta": ci_h["delta_b_minus_a"],
                        "h_score_ci95_low": ci_h["ci95_low"],
                        "h_score_ci95_high": ci_h["ci95_high"],
                        "fdr_baseline": ci_fdr["method_a"],
                        "fdr_proposed": ci_fdr["method_b"],
                        "fdr_delta": ci_fdr["delta_b_minus_a"],
                        "fdr_ci95_low": ci_fdr["ci95_low"],
                        "fdr_ci95_high": ci_fdr["ci95_high"],
                    }
                )
                print(
                    f"  [Bootstrap 10k | {amp:11s} | {rank:7s}] AmpliConformal vs {comp_method:34s}: "
                    f"dH={ci_h['delta_b_minus_a']:+.4f} [{ci_h['ci95_low']:+.4f}, {ci_h['ci95_high']:+.4f}] | "
                    f"dFDR={ci_fdr['delta_b_minus_a']:+.4f} [{ci_fdr['ci95_low']:+.4f}, {ci_fdr['ci95_high']:+.4f}]",
                    flush=True,
                )

    # === 3. Protocol C: Authentic RefSeq Cryptic NUMT & Chimera Gate ===
    print("\n=== [3/4] Evaluating Zero-Shot Stage-1 Cryptic Nuclear NUMT & Chimera Gate ===", flush=True)
    numt_gate_results = run_protocol_c_numt_chimera_gate(lora_a, ref_a, cal_a, tst_a, art_df)

    # === 4. Protocol B: Holarctic -> Tropical Megadiverse Biogeographic Shift ===
    print("\n=== [4/4] Training Holarctic-Only LoRA & Evaluating Tropical Biogeographic Shift (N=2,723) ===", flush=True)
    ref_hol = df[df["split_biogeography"] == "ref_holarctic"].reset_index(drop=True)
    cal_hol = df[df["split_biogeography"].str.startswith("calib_holarctic")].reset_index(drop=True)
    tst_trop = df[df["split_biogeography"] == "test_tropical_shift"].reset_index(drop=True)

    lora_hol = train_amplicon_invariant_lora(
        ref_hol, ROOT / "checkpoints/protocol_b_holarctic_lora", cfg=TrainConfig(epochs=5, batch_species=48, lr=4e-4)
    )
    rows_b, preds_b_list = evaluate_protocol_suite(
        lora_hol, vanilla_embedder, ref_hol, cal_hol, tst_trop, "Protocol_B_Tropical_Shift", include_baselines=True
    )
    pd.concat(preds_b_list, ignore_index=True).to_parquet(
        ROOT / "outputs/runs/m4_protocolB_tropical_predictions.parquet", index=False
    )

    out_tables = ROOT / "outputs/tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_a).to_csv(out_tables / "Milestone4_ProtocolA_LoRA_Results.csv", index=False)
    pd.DataFrame(rows_b).to_csv(out_tables / "Milestone4_ProtocolB_TropicalShift_Results.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out_tables / "Milestone4_Bootstrap10k_CIs.csv", index=False)
    (out_tables / "Milestone4_ProtocolC_CrypticNUMT_Gate.json").write_text(
        json.dumps(numt_gate_results, indent=2), encoding="utf-8"
    )
    print("\n=== MILESTONE 4 COMPLETE! ALL TABLES & 10,000x BOOTSTRAP CIs SAVED ===", flush=True)


if __name__ == "__main__":
    main()
