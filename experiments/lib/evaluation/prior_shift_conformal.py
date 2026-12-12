"""Unlabeled Prior-Shift Estimation (Saerens-EM) & Prevalence-Weighted Conformal Risk Control.

Addresses severe taxonomic novelty shift under Holarctic -> Tropical biogeographic deployment:
  - Estimates the unlabeled target survey's unseen-taxon prevalence `pi0_target` via Maximum Likelihood
    Expectation-Maximization (Saerens et al., 2002; Lipton et al., 2018) using ONLY calibration
    posteriors and unlabeled target query scores (zero target ground-truth labels!).
  - Re-weights in-reference vs. unseen-taxon calibration counts by importance ratios
    `rho1 = (1 - pi0_target) / (1 - pi0_cal)` and `rho0 = pi0_target / pi0_cal` to select a
    prior-shift-adjusted conformal threshold `tau_shift` bounding target `FDR <= alpha`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ShiftAdjustedThreshold:
    alpha_target: float
    tau: float
    pi0_calib: float
    pi0_target_estimated: float
    calib_weighted_fdr: float


def estimate_target_unseen_prevalence_em(
    calib_probs_correct: np.ndarray,
    calib_is_correct_in_ref: np.ndarray,
    unlabeled_target_probs: np.ndarray,
    max_iter: int = 80,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Estimates unlabeled target novelty/error prior `pi0_target = 1 - pi1_target` via Saerens EM."""
    y_cal = calib_is_correct_in_ref.astype(bool)
    pi1_cal = float(np.clip(y_cal.mean(), 0.01, 0.99))
    pi0_cal = 1.0 - pi1_cal

    q = np.clip(np.asarray(unlabeled_target_probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    pi1_t = pi1_cal

    for _ in range(max_iter):
        num = (pi1_t / pi1_cal) * q
        den = num + ((1.0 - pi1_t) / pi0_cal) * (1.0 - q)
        post = num / np.maximum(den, 1e-12)
        pi1_next = float(np.clip(post.mean(), 0.002, 0.998))
        if abs(pi1_next - pi1_t) < eps:
            pi1_t = pi1_next
            break
        pi1_t = pi1_next

    return round(pi0_cal, 4), round(1.0 - pi1_t, 4)


def calibrate_prior_shift_fdr_threshold(
    calib_scores: np.ndarray,
    calib_is_in_ref: np.ndarray,
    calib_is_correct: np.ndarray,
    unlabeled_target_scores: np.ndarray,
    alpha: float = 0.05,
    min_effective_calls: float = 5.0,
    max_odds_mult: float = 3.5,
) -> ShiftAdjustedThreshold:
    """Calibrates FDR threshold `tau` accounting for unlabeled unseen-taxon prevalence shift."""
    scores = np.asarray(calib_scores, dtype=np.float64)
    in_ref = np.asarray(calib_is_in_ref, dtype=bool)
    correct = np.asarray(calib_is_correct, dtype=bool)
    target_sc = np.asarray(unlabeled_target_scores, dtype=np.float64)

    # Estimate target unseen/incorrect prevalence via unlabeled EM
    pi0_cal_in, pi0_tgt_est = estimate_target_unseen_prevalence_em(scores, correct, target_sc)

    # Separate unseen-taxon prevalence shift explicitly
    pi_unseen_cal = float(np.clip((~in_ref).mean(), 0.01, 0.99))
    # Map overall correct-match drop conservatively onto unseen-taxon weight ratio
    # Clipped importance-weighted conformal odds multiplier (caps variance blow-up under extreme novelty shift)
    pi_seen_cal = 1.0 - pi_unseen_cal
    raw_seen_tgt = (1.0 - pi0_tgt_est) / max(0.05, float(correct[in_ref].mean()) if in_ref.any() else 1.0)
    pi_seen_tgt = float(np.clip(raw_seen_tgt, 0.02, 0.98))
    pi_unseen_tgt = 1.0 - pi_seen_tgt

    odds_cal = pi_unseen_cal / max(1e-4, pi_seen_cal)
    odds_tgt = pi_unseen_tgt / max(1e-4, pi_seen_tgt)
    clipped_odds_mult = float(np.clip(odds_tgt / max(1e-4, odds_cal), 1.0, max_odds_mult))

    rho_in = 1.0
    rho_out = clipped_odds_mult

    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 601)))
    grid = np.sort(grid)[::-1]

    best_tau = float(scores.max() + 1e-6)
    best_wfdr = 0.0

    for cand in grid:
        m = scores >= cand
        m_in = m & in_ref
        m_out = m & (~in_ref)

        n_in_assigned = float(m_in.sum())
        n_in_fp = float((m_in & (~correct)).sum())
        n_out_fp = float(m_out.sum())  # Every non-abstained unseen taxon is an FP!

        eff_assigned = rho_in * n_in_assigned + rho_out * n_out_fp
        if eff_assigned < min_effective_calls:
            continue

        eff_fp = rho_in * n_in_fp + rho_out * n_out_fp
        # Conservative finite-sample Laplace +1 guard scaled to effective sample size
        wfdr_hat = (1.0 + eff_fp) / (1.0 + eff_assigned)
        if wfdr_hat <= alpha:
            best_tau = float(cand)
            best_wfdr = float(eff_fp / eff_assigned)

    return ShiftAdjustedThreshold(
        alpha_target=alpha,
        tau=best_tau,
        pi0_calib=round(pi_unseen_cal, 4),
        pi0_target_estimated=round(pi_unseen_tgt, 4),
        calib_weighted_fdr=round(best_wfdr, 4),
    )
