"""Correctness calibration and target-FDR thresholds (manuscript Section 2.5).

The thresholds are Bayesian credible upper-bound rules (Eq. 8) and a heuristic label-shift
re-weighting (Eqs. 9-10). They target an FDR level approximately; they do not provide a
distribution-free finite-sample guarantee. By default the logistic calibrator (Eq. 7) and the
thresholds use the same calibration records (in-sample, as in the manuscript's Table 2); with
cross-fitting, thresholds are set on out-of-fold probabilities (manuscript Section 3.9, Table S10).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .features import RANKS
from .kmer import UNASSIGNED

DEFAULT_ALPHA = 0.05
DEFAULT_CONF_LEVEL = 0.85
#: Number of calibration-score quantiles used as candidate thresholds.
GRID_SIZE = 601
#: Minimum number of calibration calls a threshold must keep (Eq. 8).
MIN_CALLS = 10
#: Minimum effective assigned mass under label-shift weighting (Eq. 10).
MIN_EFFECTIVE_CALLS = 5.0
#: Upper clip of the unseen-taxon odds-ratio weight (Eq. 10).
MAX_ODDS_WEIGHT = 3.5
#: 8-mer switching rule at Genus/Family: affinity margin below this and 8-mer support at least SWITCH_SUPPORT.
SWITCH_MARGIN = 0.015
SWITCH_SUPPORT = 0.85
#: Folds for cross-fitted calibration; folds are grouped (by genus) so no group is in both parts.
CROSS_FIT_FOLDS = 5


def _threshold_grid(scores: np.ndarray) -> np.ndarray:
    return np.sort(np.unique(np.quantile(scores, np.linspace(0.0, 1.0, GRID_SIZE))))[::-1]


def beta_posterior_threshold(
    scores: np.ndarray,
    is_correct: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    conf_level: float = DEFAULT_CONF_LEVEL,
    min_calls: int = MIN_CALLS,
) -> float:
    """Lowest grid threshold whose Beta(FP + 1, TP + 1) ``conf_level`` quantile is at most ``alpha``.

    Candidate thresholds are ``GRID_SIZE`` quantiles of the calibration scores; a threshold must keep
    at least ``min_calls`` calls. If none qualifies, the threshold is above every score (abstain).
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(is_correct, dtype=bool)
    tau = float(scores.max() + 1e-6)
    for cand in _threshold_grid(scores):
        kept = scores >= cand
        n_kept = int(kept.sum())
        if n_kept < min_calls:
            continue
        n_fp = int((~correct[kept]).sum())
        if float(beta_dist.ppf(conf_level, n_fp + 1.0, (n_kept - n_fp) + 1.0)) <= alpha:
            tau = float(cand)
    return tau


def estimate_target_correct_prior(
    calib_probs: np.ndarray,
    calib_is_correct: np.ndarray,
    target_probs: np.ndarray,
    max_iter: int = 80,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Saerens-EM estimate of the target's share of incorrect calls (Eq. 9).

    Returns ``(pi0_calibration, pi0_target)`` rounded to four decimals, where pi0 = 1 - pi1 is the
    prior probability of an incorrect top call.
    """
    pi1_cal = float(np.clip(np.asarray(calib_is_correct, dtype=bool).mean(), 0.01, 0.99))
    pi0_cal = 1.0 - pi1_cal
    q = np.clip(np.asarray(target_probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    pi1_t = pi1_cal
    for _ in range(max_iter):
        num = (pi1_t / pi1_cal) * q
        den = num + ((1.0 - pi1_t) / pi0_cal) * (1.0 - q)
        pi1_next = float(np.clip((num / np.maximum(den, 1e-12)).mean(), 0.002, 0.998))
        if abs(pi1_next - pi1_t) < eps:
            pi1_t = pi1_next
            break
        pi1_t = pi1_next
    return round(pi0_cal, 4), round(1.0 - pi1_t, 4)


@dataclass(frozen=True)
class ShiftAdjustedThreshold:
    alpha: float
    tau: float
    pi_unseen_calibration: float
    pi_unseen_target_estimated: float
    weighted_fdr_calibration: float


def label_shift_threshold(
    calib_scores: np.ndarray,
    calib_in_reference: np.ndarray,
    calib_is_correct: np.ndarray,
    target_scores: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    min_effective_calls: float = MIN_EFFECTIVE_CALLS,
    max_odds_weight: float = MAX_ODDS_WEIGHT,
) -> ShiftAdjustedThreshold:
    """Threshold for a target with more unseen taxa than the calibration set (Eq. 10, heuristic).

    Calls on unseen calibration taxa are up-weighted by the clipped ratio of the estimated target
    and calibration unseen-taxon odds; the threshold is the lowest grid value whose Laplace-smoothed
    weighted FDR is at most ``alpha``.
    """
    scores = np.asarray(calib_scores, dtype=np.float64)
    in_ref = np.asarray(calib_in_reference, dtype=bool)
    correct = np.asarray(calib_is_correct, dtype=bool)

    _, pi0_tgt = estimate_target_correct_prior(scores, correct, np.asarray(target_scores, dtype=np.float64))
    pi_unseen_cal = float(np.clip((~in_ref).mean(), 0.01, 0.99))
    pi_seen_cal = 1.0 - pi_unseen_cal
    acc_in_ref = float(correct[in_ref].mean()) if in_ref.any() else 1.0
    pi_seen_tgt = float(np.clip((1.0 - pi0_tgt) / max(0.05, acc_in_ref), 0.02, 0.98))
    pi_unseen_tgt = 1.0 - pi_seen_tgt

    odds_cal = pi_unseen_cal / max(1e-4, pi_seen_cal)
    odds_tgt = pi_unseen_tgt / max(1e-4, pi_seen_tgt)
    rho_out = float(np.clip(odds_tgt / max(1e-4, odds_cal), 1.0, max_odds_weight))
    rho_in = 1.0

    tau = float(scores.max() + 1e-6)
    wfdr = 0.0
    for cand in _threshold_grid(scores):
        kept = scores >= cand
        kept_in = kept & in_ref
        n_in = float(kept_in.sum())
        n_in_fp = float((kept_in & ~correct).sum())
        n_out_fp = float((kept & ~in_ref).sum())  # every call on an unseen taxon is a false discovery
        eff_assigned = rho_in * n_in + rho_out * n_out_fp
        if eff_assigned < min_effective_calls:
            continue
        eff_fp = rho_in * n_in_fp + rho_out * n_out_fp
        if (1.0 + eff_fp) / (1.0 + eff_assigned) <= alpha:
            tau = float(cand)
            wfdr = float(eff_fp / eff_assigned)

    return ShiftAdjustedThreshold(
        alpha=alpha,
        tau=tau,
        pi_unseen_calibration=round(pi_unseen_cal, 4),
        pi_unseen_target_estimated=round(pi_unseen_tgt, 4),
        weighted_fdr_calibration=round(wfdr, 4),
    )


def assign_top_down(
    preds: dict[str, list[str]], probs: dict[str, np.ndarray], thresholds: dict[str, float]
) -> pd.DataFrame:
    """Family -> Genus -> Species, stopping at the first rank whose probability is below its threshold."""
    n = len(next(iter(preds.values())))
    rows = []
    for i in range(n):
        rec = {r: UNASSIGNED for r in RANKS}
        deepest = "unassigned"
        for r in RANKS:
            label = preds[r][i]
            if label and label != UNASSIGNED and float(probs[r][i]) >= thresholds[r]:
                rec[r] = label
                deepest = r
            else:
                break
        rec["deepest_assigned_rank"] = deepest
        rows.append(rec)
    return pd.DataFrame(rows)


def _out_of_fold_probabilities(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Calibration probabilities from calibrators fitted without the record's group fold."""
    if len(groups) != len(y):
        raise ValueError("cross_fit_groups must have one label per calibration record")
    n_folds = min(CROSS_FIT_FOLDS, len(set(groups)))
    if n_folds < 2:
        raise ValueError("cross-fitting needs calibration records from at least two groups")
    oof = np.zeros(len(y))
    for fit_idx, score_idx in GroupKFold(n_splits=n_folds).split(x, y, groups):
        scaler = StandardScaler().fit(x[fit_idx])
        model = LogisticRegression(C=1.0, max_iter=400, random_state=2026)
        model.fit(scaler.transform(x[fit_idx]), y[fit_idx].astype(int))
        oof[score_idx] = model.predict_proba(scaler.transform(x[score_idx]))[:, 1]
    return oof


@dataclass
class CalibratedAssignment:
    assignments: pd.DataFrame
    probabilities: dict[str, np.ndarray]
    thresholds: dict[str, dict]


def calibrate_and_assign(
    cal_preds: dict[str, list[str]],
    cal_feats: dict[str, np.ndarray],
    query_preds: dict[str, list[str]],
    query_feats: dict[str, np.ndarray],
    cal_labels: pd.DataFrame,
    cal_in_reference: dict[str, np.ndarray],
    cal_kmer: pd.DataFrame,
    query_kmer: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    conf_level: float = DEFAULT_CONF_LEVEL,
    label_shift: bool = False,
    cross_fit_groups: np.ndarray | None = None,
) -> CalibratedAssignment:
    """Fuse codon and 8-mer features, fit per-rank logistic calibrators and assign under target FDR.

    The eight features per rank (Eq. 7) are the six codon/amino-acid features plus the 8-mer
    bootstrap support and agreement between the codon and 8-mer labels. At Genus and Family, the
    8-mer label replaces the codon label when the affinity margin is below ``SWITCH_MARGIN`` and the
    8-mer support is at least ``SWITCH_SUPPORT``. A call is correct when the true taxon is in the
    reference set and equals the predicted label.

    With ``cross_fit_groups`` (one group label per calibration record, e.g. its genus), thresholds are
    set on ``CROSS_FIT_FOLDS``-fold out-of-fold calibration probabilities, folds grouped by these labels;
    query probabilities still come from the calibrator fitted on all calibration records.
    """
    query_probs: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    meta: dict[str, dict] = {}
    out_preds: dict[str, list[str]] = {}

    for r in RANKS:
        c_lab = np.array(cal_preds[r], dtype=object)
        q_lab = np.array(query_preds[r], dtype=object)

        c_agree = (c_lab == cal_kmer[r].to_numpy()).astype(np.float64)[:, None]
        q_agree = (q_lab == query_kmer[r].to_numpy()).astype(np.float64)[:, None]
        x_cal = np.hstack([cal_feats[r], cal_kmer[f"{r}_conf"].to_numpy()[:, None], c_agree])
        x_query = np.hstack([query_feats[r], query_kmer[f"{r}_conf"].to_numpy()[:, None], q_agree])
        if r in ("genus", "family"):
            c_swap = (cal_feats[r][:, 5] < SWITCH_MARGIN) & (cal_kmer[f"{r}_conf"].to_numpy() >= SWITCH_SUPPORT)
            q_swap = (query_feats[r][:, 5] < SWITCH_MARGIN) & (query_kmer[f"{r}_conf"].to_numpy() >= SWITCH_SUPPORT)
            c_lab = np.where(c_swap, cal_kmer[r].to_numpy(), c_lab)
            q_lab = np.where(q_swap, query_kmer[r].to_numpy(), q_lab)
        out_preds[r] = q_lab.tolist()

        y_cal = cal_in_reference[r] & (c_lab == cal_labels[r].to_numpy())
        if y_cal.sum() >= 5 and (~y_cal).sum() >= 5:
            scaler = StandardScaler()
            xc = scaler.fit_transform(x_cal)
            xq = scaler.transform(x_query)
            model = LogisticRegression(C=1.0, max_iter=400, random_state=2026).fit(xc, y_cal.astype(int))
            cal_prob = model.predict_proba(xc)[:, 1]
            query_probs[r] = model.predict_proba(xq)[:, 1]
            if cross_fit_groups is not None:
                cal_prob = _out_of_fold_probabilities(x_cal, y_cal, np.asarray(cross_fit_groups))
        else:
            cal_prob = x_cal[:, 0]
            query_probs[r] = x_query[:, 0]

        if label_shift:
            st = label_shift_threshold(cal_prob, cal_in_reference[r], y_cal, query_probs[r], alpha=alpha)
            thresholds[r] = st.tau
            meta[r] = {
                "pi_unseen_calib": st.pi_unseen_calibration,
                "pi_unseen_target_est": st.pi_unseen_target_estimated,
                "tau": round(st.tau, 4),
            }
        else:
            thresholds[r] = beta_posterior_threshold(cal_prob, y_cal, alpha=alpha, conf_level=conf_level)
            meta[r] = {"tau": round(thresholds[r], 4)}

    return CalibratedAssignment(assign_top_down(out_preds, query_probs, thresholds), query_probs, meta)
