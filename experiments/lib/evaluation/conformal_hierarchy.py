"""Hierarchical Conformal Risk Control (CRC) & Cluster-Stratified Paired Bootstrap Evaluation.

Implements:
  1. Finite-sample Risk-Controlling Prediction / Learn-Then-Test threshold calibration
     (Angelopoulos et al., 2024) bounding False Discovery Rate (FDR <= alpha) across
     hierarchical taxonomic ranks: Family -> Subfamily -> Genus -> Species.
  2. Open-set & Selective Classification metrics:
       - Empirical FDR & Over-Classification Rate (OCR on unseen taxa)
       - Selective Accuracy & Coverage at target alpha
       - Area Under the Risk-Coverage Curve (AURC)
       - Harmonic H-score (harmonic mean of closed-set species accuracy and open-set rejection rate)
  3. 10,000-iteration Cluster-Stratified Paired Bootstrap 95% Confidence Intervals
     (resampling species/genus clusters rather than individual sequences to prevent haplotype pseudo-replication).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


RANKS_COARSE_TO_FINE = ("family", "subfamily", "genus", "species")


@dataclass
class RankThreshold:
    rank: str
    alpha_target: float
    tau: float
    calib_empirical_fdr: float
    calib_coverage: float


def calibrate_fdr_threshold(
    scores: np.ndarray,
    is_correct_when_assigned: np.ndarray,
    alpha: float = 0.05,
    min_calls: int = 10,
) -> RankThreshold:
    """Finds the smallest threshold `tau` controlling finite-sample regularized FDR <= `alpha`.

    Uses the finite-sample conservative FDR estimator:
        FDR_hat(tau) = (1 + FP(tau)) / max(1, Assigned(tau))
    scanning candidate thresholds from high to low and selecting the lowest `tau`
    such that FDR_hat(tau) <= alpha (maximizing coverage subject to risk control).
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(is_correct_when_assigned, dtype=bool)
    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 501)))
    grid = np.sort(grid)[::-1]  # High confidence -> low confidence

    best_tau = float(scores.max() + 1e-6)
    best_fdr = 0.0
    best_cov = 0.0

    n = len(scores)
    for cand in grid:
        mask = scores >= cand
        n_assigned = int(mask.sum())
        if n_assigned < min_calls:
            continue
        n_fp = int((~correct[mask]).sum())
        # Finite-sample +1 Laplace upper guard (conformal risk control style)
        fdr_hat = (1.0 + n_fp) / (1.0 + n_assigned)
        if fdr_hat <= alpha:
            best_tau = float(cand)
            best_fdr = float(n_fp / n_assigned)
            best_cov = float(n_assigned / n)

    return RankThreshold(
        rank="",
        alpha_target=alpha,
        tau=best_tau,
        calib_empirical_fdr=round(best_fdr, 4),
        calib_coverage=round(best_cov, 4),
    )


def assign_hierarchically(
    rank_preds: dict[str, list[str]],
    rank_scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> pd.DataFrame:
    """Top-down hierarchical stopping: Family -> Subfamily -> Genus -> Species.

    Halts immediately when confidence at rank `r` falls below `thresholds[r]`, preventing
    forced fine-rank hallucinations on novel species or novel genera.
    """
    n = len(next(iter(rank_preds.values())))
    out_rows = []
    for i in range(n):
        assigned = {r: "UNASSIGNED" for r in RANKS_COARSE_TO_FINE}
        deepest_rank = "unassigned"
        for r in RANKS_COARSE_TO_FINE:
            if r not in rank_preds or r not in rank_scores:
                continue
            pred_label = rank_preds[r][i]
            sc = float(rank_scores[r][i])
            if pred_label and pred_label != "UNASSIGNED" and sc >= thresholds[r]:
                assigned[r] = pred_label
                deepest_rank = r
            else:
                break
        assigned["deepest_assigned_rank"] = deepest_rank
        out_rows.append(assigned)
    return pd.DataFrame(out_rows)


def compute_rank_metrics(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    is_in_reference: np.ndarray,
) -> dict[str, float]:
    """Computes FDR, Selective Accuracy, Coverage, Over-Classification Rate (OCR), and H-score at a given rank.

    - For queries whose true taxon IS in the reference (`is_in_reference == True`), a correct call requires
      `pred == true`; an incorrect non-abstained call is a False Discovery (FP).
    - For queries whose true taxon is ABSENT from the reference (`is_in_reference == False`, i.e. unseen species/genus),
      ANY non-abstained call at that rank is an Over-Classification error (FP)!
    """
    assigned = (pred_labels != "UNASSIGNED") & (pred_labels != "")
    n_total = len(pred_labels)
    n_assigned = int(assigned.sum())

    correct_assigned = assigned & is_in_reference & (pred_labels == true_labels)
    fp_assigned = assigned & (~correct_assigned)

    coverage = n_assigned / max(1, n_total)
    fdr = float(fp_assigned.sum() / n_assigned) if n_assigned > 0 else 0.0
    sel_acc = 1.0 - fdr if n_assigned > 0 else 1.0

    in_mask = is_in_reference.astype(bool)
    out_mask = ~in_mask

    closed_acc = float((assigned[in_mask] & (pred_labels[in_mask] == true_labels[in_mask])).mean()) if in_mask.any() else np.nan
    ocr_unseen = float(assigned[out_mask].mean()) if out_mask.any() else np.nan
    true_abstention = 1.0 - ocr_unseen if not np.isnan(ocr_unseen) else np.nan

    if not np.isnan(closed_acc) and not np.isnan(true_abstention):
        h_score = float(2.0 * closed_acc * true_abstention / (closed_acc + true_abstention)) if (closed_acc + true_abstention) > 0 else 0.0
    else:
        h_score = np.nan

    return {
        "coverage": round(float(coverage), 4),
        "selective_accuracy": round(float(sel_acc), 4),
        "empirical_fdr": round(float(fdr), 4),
        "closed_set_recall": round(float(closed_acc), 4) if not np.isnan(closed_acc) else -1.0,
        "over_classification_rate": round(float(ocr_unseen), 4) if not np.isnan(ocr_unseen) else -1.0,
        "harmonic_h_score": round(float(h_score), 4) if not np.isnan(h_score) else -1.0,
    }


def paired_cluster_bootstrap_ci(
    clusters: np.ndarray,
    metric_fn,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    true_labels: np.ndarray,
    is_in_ref: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, float]:
    """10,000-iteration cluster-paired bootstrap 95% CI for `metric(B) - metric(A)`.

    Resamples biological clusters (e.g., distinct species) with replacement so multi-haplotype
    species are drawn together as block units.
    """
    rng = np.random.default_rng(seed)
    uniq_clusters, inv = np.unique(clusters, return_inverse=True)
    cluster_to_idx = [np.where(inv == i)[0] for i in range(len(uniq_clusters))]
    n_c = len(uniq_clusters)

    obs_a = metric_fn(preds_a, true_labels, is_in_ref)
    obs_b = metric_fn(preds_b, true_labels, is_in_ref)
    obs_diff = obs_b - obs_a

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_c = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([cluster_to_idx[c] for c in sampled_c])
        val_a = metric_fn(preds_a[idx], true_labels[idx], is_in_ref[idx])
        val_b = metric_fn(preds_b[idx], true_labels[idx], is_in_ref[idx])
        diffs[b] = val_b - val_a

    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {
        "method_a": round(float(obs_a), 4),
        "method_b": round(float(obs_b), 4),
        "delta_b_minus_a": round(float(obs_diff), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }
