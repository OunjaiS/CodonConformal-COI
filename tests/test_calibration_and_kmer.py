import numpy as np
import pandas as pd
from scipy.stats import beta

from codonconformal_coi.calibration import (
    assign_top_down,
    beta_posterior_threshold,
    estimate_target_correct_prior,
    label_shift_threshold,
)
from codonconformal_coi.kmer import UNASSIGNED, NaiveBayes8mer, extract_8mers


def test_threshold_keeps_high_scores_at_low_error_when_scores_separate():
    scores = np.r_[np.linspace(0.9, 1.0, 200), np.linspace(0.0, 0.4, 200)]
    correct = np.r_[np.ones(200, bool), np.zeros(200, bool)]
    tau = beta_posterior_threshold(scores, correct, alpha=0.05, conf_level=0.85)
    kept = scores >= tau
    assert kept.sum() >= 200  # every correct call is kept
    assert (~correct[kept]).mean() <= 0.05  # and the few low-score errors admitted stay under alpha


def test_threshold_rule_bounds_the_posterior_quantile():
    rng = np.random.default_rng(0)
    scores = rng.random(2000)
    correct = rng.random(2000) < scores  # higher score, more often correct
    tau = beta_posterior_threshold(scores, correct, alpha=0.05, conf_level=0.85)
    kept = scores >= tau
    fp = int((~correct[kept]).sum())
    assert beta.ppf(0.85, fp + 1, kept.sum() - fp + 1) <= 0.05


def test_all_wrong_calibration_abstains():
    scores = np.linspace(0, 1, 100)
    tau = beta_posterior_threshold(scores, np.zeros(100, bool))
    assert tau > scores.max()


def test_em_recovers_calibration_prior_when_target_matches():
    rng = np.random.default_rng(1)
    probs = rng.random(5000)
    correct = rng.random(5000) < probs
    pi0_cal, pi0_tgt = estimate_target_correct_prior(probs, correct, probs)
    assert abs(pi0_cal - pi0_tgt) < 0.05


def test_label_shift_threshold_is_not_looser_than_needed():
    rng = np.random.default_rng(2)
    n = 3000
    in_ref = rng.random(n) < 0.5
    correct = in_ref & (rng.random(n) < 0.9)
    scores = np.where(correct, rng.uniform(0.5, 1.0, n), rng.uniform(0.0, 0.7, n))
    target = rng.uniform(0.0, 0.6, n)  # mostly novel target
    st = label_shift_threshold(scores, in_ref, correct, target, alpha=0.05)
    assert 0.0 <= st.tau <= scores.max() + 1e-6
    assert st.pi_unseen_target_estimated >= st.pi_unseen_calibration


def test_assignment_stops_at_first_failing_rank():
    preds = {"family": ["F1", "F2"], "genus": ["G1", "G2"], "species": ["S1", "S2"]}
    probs = {"family": np.array([0.9, 0.9]), "genus": np.array([0.9, 0.1]), "species": np.array([0.9, 0.9])}
    out = assign_top_down(preds, probs, {"family": 0.5, "genus": 0.5, "species": 0.5})
    assert out.loc[0, "species"] == "S1" and out.loc[0, "deepest_assigned_rank"] == "species"
    assert out.loc[1, "genus"] == UNASSIGNED and out.loc[1, "species"] == UNASSIGNED
    assert out.loc[1, "deepest_assigned_rank"] == "family"


def test_extract_8mers():
    assert len(extract_8mers("ACGTACGTAC")) == 3
    assert len(extract_8mers("ACGTNACGTACGT")) == 1
    assert len(extract_8mers("ACG")) == 0


def test_naive_bayes_recovers_reference_species(reference):
    ref = reference.groupby("family").head(3).reset_index(drop=True)
    model = NaiveBayes8mer().fit(ref)
    out = model.predict(ref["leray_313"].tolist()[:30], n_boot=50, cutoff=None)
    assert (out["family"].to_numpy() == ref["family"].to_numpy()[:30]).mean() > 0.9
    assert set(out.columns) == {"family", "genus", "species", "family_conf", "genus_conf", "species_conf"}
    assert isinstance(out, pd.DataFrame)
