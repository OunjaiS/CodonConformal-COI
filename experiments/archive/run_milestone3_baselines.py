"""Milestone 3 Runner: Ecological & Foundation Model Baselines + Conformal Risk Control Evaluation.

Evaluates on Frozen Milestone 2 Splits (`coleoptera_coi_benchmark_v1.parquet`):
  1. `VSEARCH_LCA` (97 / 90 / 85 / 80% identity thresholds + 1% top-margin LCA)
  2. `SINTAX_0.80` and `SINTAX_0.50` (standard & relaxed k-mer bootstrap thresholds)
  3. `BarcodeBERT_Vanilla_Top1` (raw unaligned input — demonstrates reading-phase & positional collapse)
  4. `BarcodeBERT_Aligned_Top1` (zero-shot Folmer coordinate prefix masking, forced top-1)
  5. `BarcodeBERT_Aligned_CRC_5pct` (zero-shot Folmer coordinate prefix masking + Conformal Risk Control @ alpha=5%)

Evaluates across all three metabarcoding amplicons (`folmer_658`, `bf3_br2_418`, `leray_313`)
and saves per-query predictions for paired 10,000-iteration cluster bootstrap testing in Milestone 4.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.lib.data.amplicon_slicer import prefix_align_to_folmer_coordinate  # noqa: E402
from experiments.lib.evaluation.conformal_hierarchy import (  # noqa: E402
    RANKS_COARSE_TO_FINE,
    assign_hierarchically,
    calibrate_fdr_threshold,
    compute_rank_metrics,
)
from experiments.lib.models.barcodebert_diagnostics import BarcodeBertEmbedder  # noqa: E402
from experiments.lib.models.vsearch_baselines import run_vsearch_lca, run_vsearch_sintax  # noqa: E402


AMPLICON_OFFSETS = {
    "folmer_658": 0,
    "bf3_br2_418": 240,
    "leray_313": 345,
}


def exact_topk_ip(ref_vecs: np.ndarray, qry_vecs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine/inner-product top-k search via Apple Accelerate BLAS (avoids libomp conflict with PyTorch)."""
    k = min(k, len(ref_vecs))
    sim_mat = qry_vecs.astype(np.float32) @ ref_vecs.astype(np.float32).T
    part = np.argpartition(-sim_mat, kth=k - 1, axis=1)[:, :k]
    part_sims = np.take_along_axis(sim_mat, part, axis=1)
    order = np.argsort(-part_sims, axis=1)
    top_idxs = np.take_along_axis(part, order, axis=1)
    top_sims = np.take_along_axis(part_sims, order, axis=1)
    return top_sims, top_idxs


def knn_rank_predictions_and_scores(
    ref_vecs: np.ndarray,
    qry_vecs: np.ndarray,
    ref_df: pd.DataFrame,
    k: int = 20,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    """Computes top-k cosine retrieval predictions and margin-calibrated confidence scores per rank."""
    sims, idxs = exact_topk_ip(ref_vecs, qry_vecs, k)

    rank_cols = {r: ref_df[r].to_numpy() for r in RANKS_COARSE_TO_FINE}
    preds: dict[str, list[str]] = {r: [] for r in RANKS_COARSE_TO_FINE}
    scores: dict[str, np.ndarray] = {r: np.zeros(len(qry_vecs), dtype=np.float64) for r in RANKS_COARSE_TO_FINE}

    for i in range(len(qry_vecs)):
        row_sims = np.clip(sims[i], 0.0, 1.0)
        row_idxs = idxs[i]
        top1_sim = float(row_sims[0])
        weights = np.exp((row_sims - top1_sim) / 0.04)

        for r in RANKS_COARSE_TO_FINE:
            labels = rank_cols[r][row_idxs]
            best_label = str(labels[0])
            same_mask = labels == best_label
            diff_sims = row_sims[~same_mask]
            # If all top-k neighbors share the same rank label, runner-up is bounded by k-th neighbor similarity
            runner_up_sim = float(diff_sims[0]) if len(diff_sims) > 0 else float(row_sims[-1])
            margin = max(0.0, top1_sim - runner_up_sim)
            vote_frac = float(weights[same_mask].sum() / weights.sum())
            # Pure similarity dominates open-set novelty detection; margin & vote refine sister-species ties
            conf = 0.72 * top1_sim + 0.18 * min(1.0, margin * 6.0) + 0.10 * vote_frac
            preds[r].append(best_label)
            scores[r][i] = conf

    return preds, scores


def main() -> None:
    bench_pq = ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet"
    df = pd.read_parquet(bench_pq)

    ref_df = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    calib_df = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    test_df = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)

    ref_taxa = {r: set(ref_df[r]) for r in RANKS_COARSE_TO_FINE}
    calib_in_ref = {r: calib_df[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}
    test_in_ref = {r: test_df[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}

    print(f"[Milestone 3] Protocol A: Ref={len(ref_df):,}, Calib={len(calib_df):,}, Test={len(test_df):,}", flush=True)

    embedder = BarcodeBertEmbedder()
    t0 = time.perf_counter()
    ref_vecs = embedder.embed(ref_df["folmer_658"].tolist(), batch_size=128)
    print(f"  Embedded {len(ref_df):,} 658-bp references in {time.perf_counter() - t0:.1f}s.", flush=True)

    all_results: list[dict] = []
    saved_preds: list[pd.DataFrame] = []

    for amp_col, offset in AMPLICON_OFFSETS.items():
        print(f"\n=== Evaluating Amplicon Window: {amp_col} (offset={offset}) ===", flush=True)

        # 1. VSEARCH + LCA
        t_vs = time.perf_counter()
        vs_lca = run_vsearch_lca(ref_df, test_df, ref_seq_col="folmer_658", query_seq_col=amp_col)
        dt_vs = time.perf_counter() - t_vs

        # 2. SINTAX (0.80 and 0.50)
        t_sx80 = time.perf_counter()
        vs_sintax80 = run_vsearch_sintax(ref_df, test_df, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.80)
        dt_sx80 = time.perf_counter() - t_sx80

        t_sx50 = time.perf_counter()
        vs_sintax50 = run_vsearch_sintax(ref_df, test_df, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.50)
        dt_sx50 = time.perf_counter() - t_sx50

        # 3. BarcodeBERT Vanilla Raw (Top-1 forced)
        t_bb_raw = time.perf_counter()
        test_raw_vecs = embedder.embed(test_df[amp_col].tolist(), batch_size=128)
        raw_preds, raw_scores = knn_rank_predictions_and_scores(ref_vecs, test_raw_vecs, ref_df)
        dt_bb_raw = time.perf_counter() - t_bb_raw

        # 4. BarcodeBERT Coordinate-Aligned + Conformal Risk Control (alpha = 0.05)
        t_bb_aln = time.perf_counter()
        if offset == 0:
            calib_aln_vecs = embedder.embed(calib_df[amp_col].tolist(), batch_size=128)
            test_aln_vecs = test_raw_vecs
        else:
            calib_aln_seqs = [prefix_align_to_folmer_coordinate(s, offset) for s in calib_df[amp_col]]
            test_aln_seqs = [prefix_align_to_folmer_coordinate(s, offset) for s in test_df[amp_col]]
            calib_aln_vecs = embedder.embed(calib_aln_seqs, batch_size=128)
            test_aln_vecs = embedder.embed(test_aln_seqs, batch_size=128)

        cal_preds, cal_scores = knn_rank_predictions_and_scores(ref_vecs, calib_aln_vecs, ref_df)
        aln_preds, aln_scores = knn_rank_predictions_and_scores(ref_vecs, test_aln_vecs, ref_df)

        taus: dict[str, float] = {}
        for r in RANKS_COARSE_TO_FINE:
            cal_correct = calib_in_ref[r] & (np.array(cal_preds[r]) == calib_df[r].to_numpy())
            rt = calibrate_fdr_threshold(cal_scores[r], cal_correct, alpha=0.05)
            taus[r] = rt.tau
        crc_assigned = assign_hierarchically(aln_preds, aln_scores, taus)
        dt_bb_aln = time.perf_counter() - t_bb_aln

        methods = [
            ("VSEARCH_LCA", {r: vs_lca[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, dt_vs),
            ("SINTAX_0.80", {r: vs_sintax80[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, dt_sx80),
            ("SINTAX_0.50", {r: vs_sintax50[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, dt_sx50),
            ("BarcodeBERT_Vanilla_Top1", {r: np.array(raw_preds[r]) for r in RANKS_COARSE_TO_FINE}, dt_bb_raw),
            ("BarcodeBERT_Aligned_Top1", {r: np.array(aln_preds[r]) for r in RANKS_COARSE_TO_FINE}, dt_bb_aln),
            ("BarcodeBERT_Aligned_CRC_5pct", {r: crc_assigned[r].to_numpy() for r in RANKS_COARSE_TO_FINE}, dt_bb_aln),
        ]

        for mname, mpreds, elapsed in methods:
            p_df = pd.DataFrame(
                {
                    "accession": test_df["accession"],
                    "split_global": test_df["split_global"],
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
            saved_preds.append(p_df)

            for r in ("species", "genus", "family"):
                m = compute_rank_metrics(mpreds[r], test_df[r].to_numpy(), test_in_ref[r])
                row = {
                    "amplicon": amp_col,
                    "method": mname,
                    "rank": r,
                    "query_throughput_seq_per_s": round(len(test_df) / max(1e-3, elapsed), 1),
                    **m,
                }
                all_results.append(row)
                if r in ("species", "genus"):
                    print(
                        f"  [{mname:30s} | {r:7s}] FDR={m['empirical_fdr']:.3f} "
                        f"OCR_unseen={m['over_classification_rate']:.3f} "
                        f"ClosedRec={m['closed_set_recall']:.3f} H={m['harmonic_h_score']:.3f}",
                        flush=True,
                    )

    out_dir = ROOT / "outputs/tables"
    runs_dir = ROOT / "outputs/runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    pd.concat(saved_preds, ignore_index=True).to_parquet(runs_dir / "m3_protocolA_predictions.parquet", index=False)
    res_df = pd.DataFrame(all_results)
    res_df.to_csv(out_dir / "Milestone3_Baseline_Results.csv", index=False)
    (out_dir / "Milestone3_Baseline_Results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[Milestone 3 Complete] Saved -> {out_dir / 'Milestone3_Baseline_Results.csv'}", flush=True)


if __name__ == "__main__":
    main()
