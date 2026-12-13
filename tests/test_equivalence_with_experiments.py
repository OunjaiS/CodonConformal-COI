"""The package must compute exactly what the manuscript experiments computed (experiments/).

Compares each pipeline stage on Protocol A Leray-313 calibration and test reads.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from codonconformal_coi.anchoring import anchor_batch, fit_reference_profile
from codonconformal_coi.calibration import calibrate_and_assign
from codonconformal_coi.features import RANKS, rank_candidates_and_features
from codonconformal_coi.kmer import NaiveBayes8mer
from codonconformal_coi.translation import translate_table5

pytestmark = [pytest.mark.slow, pytest.mark.experiments]
old_v3 = pytest.importorskip("experiments.run_v3_benchmark", reason="needs experiments/ and the ml extra")
old_v3b = pytest.importorskip("experiments.run_v3b_calibration_and_numt_cleanup")
old_kmer = pytest.importorskip("experiments.lib.models.rdp_uchime_baselines")

N_TEST = 300
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stages(benchmark, reference):
    cal = benchmark[benchmark["split_global"].str.startswith("calib_")].reset_index(drop=True)
    test = (
        benchmark[benchmark["split_global"].str.startswith("test_")]
        .sample(N_TEST, random_state=7)
        .reset_index(drop=True)
    )
    ref_nt = np.array([np.frombuffer(s.encode(), dtype=np.uint8) for s in reference["folmer_658"]], dtype=np.uint8)
    ref_aa = np.array(
        [np.frombuffer(translate_table5(s, frame=1)[0].encode(), dtype=np.uint8) for s in reference["folmer_658"]],
        dtype=np.uint8,
    )
    return cal, test, ref_nt, ref_aa


def test_reference_profile(reference):
    new = fit_reference_profile(reference)
    old = old_v3.fit_coleoptera_pssm(reference)
    np.testing.assert_array_equal(new.log_pssm, old[0])
    np.testing.assert_array_equal(new.gc1, old[1])
    np.testing.assert_array_equal(new.gc2, old[2])


def test_overhanging_reads_anchor_identically(reference):
    prof = fit_reference_profile(reference)
    reads = [
        "GGTCAACAAATCATAAAGATATTGG"[-k:] + s[:length]
        for s in reference["folmer_658"][:5]
        for k in (2, 25)
        for length in (313, 658)
    ]
    _, _, infos = anchor_batch(reads, prof.log_pssm)
    assert infos == old_v3.pssm_blind_anchor_batch(reads, prof.log_pssm)[4]


def test_full_pipeline_matches(reference, stages):
    cal, test, ref_nt, ref_aa = stages
    prof = fit_reference_profile(reference)
    cal_in_ref = {r: cal[r].isin(set(reference[r])).to_numpy() for r in RANKS}

    n_cal_nt, n_cal_aa, n_cal_info = anchor_batch(cal["leray_313"].tolist(), prof.log_pssm)
    n_q_nt, n_q_aa, n_q_info = anchor_batch(test["leray_313"].tolist(), prof.log_pssm)
    _, o_cal_nt, o_cal_aa, _, o_cal_info = old_v3.pssm_blind_anchor_batch(cal["leray_313"].tolist(), prof.log_pssm)
    _, o_q_nt, o_q_aa, _, _ = old_v3.pssm_blind_anchor_batch(test["leray_313"].tolist(), prof.log_pssm)
    np.testing.assert_array_equal(n_cal_nt, o_cal_nt)
    np.testing.assert_array_equal(n_q_aa, o_q_aa)
    assert n_cal_info == o_cal_info

    n_cp, n_cf = rank_candidates_and_features(reference, ref_nt, ref_aa, n_cal_nt, n_cal_aa)
    n_qp, n_qf = rank_candidates_and_features(reference, ref_nt, ref_aa, n_q_nt, n_q_aa)
    mode = "3_CodonConformal_Full_GPUFree"
    o_cp, o_cf = old_v3.extract_codon_and_foundation_features(reference, ref_nt, ref_aa, o_cal_nt, o_cal_aa, mode=mode)
    o_qp, o_qf = old_v3.extract_codon_and_foundation_features(reference, ref_nt, ref_aa, o_q_nt, o_q_aa, mode=mode)
    for r in RANKS:
        assert n_cp[r] == o_cp[r] and n_qp[r] == o_qp[r]
        np.testing.assert_array_equal(n_cf[r], o_cf[r])
        np.testing.assert_array_equal(n_qf[r], o_qf[r])

    new_nb = NaiveBayes8mer().fit(reference)
    old_nb = old_kmer.RDPNaiveBayes8mer().fit(reference, seq_col="folmer_658")
    n_ck = new_nb.predict(cal["leray_313"].tolist(), cutoff=None)
    n_qk = new_nb.predict(test["leray_313"].tolist(), cutoff=None)
    pd.testing.assert_frame_equal(n_ck, old_nb.predict(cal["leray_313"].tolist(), cutoff=None))
    pd.testing.assert_frame_equal(n_qk, old_nb.predict(test["leray_313"].tolist(), cutoff=None))

    for shift in (False, True):
        new = calibrate_and_assign(
            n_cp, n_cf, n_qp, n_qf, cal, cal_in_ref, n_ck, n_qk, conf_level=0.85, label_shift=shift
        )
        old_assigned, old_probs, _ = old_v3b.fit_codon_conformal_hybrid(
            o_cp,
            o_cf,
            o_qp,
            o_qf,
            cal,
            cal_in_ref,
            cal_rdp=n_ck,
            tst_rdp=n_qk,
            alpha=0.05,
            conf_level=0.85,
            use_prior_shift=shift,
        )
        pd.testing.assert_frame_equal(new.assignments, old_assigned)
        for r in RANKS:
            np.testing.assert_array_equal(new.probabilities[r], old_probs[r])

    # --cross-fit reproduces the genus-grouped 5-fold thresholds of the cross-fitting audit (Table S10).
    crossed = calibrate_and_assign(
        n_cp, n_cf, n_qp, n_qf, cal, cal_in_ref, n_ck, n_qk, conf_level=0.85, cross_fit_groups=cal["genus"].to_numpy()
    )
    audit = pd.read_csv(ROOT / "outputs/tables/V11_CrossFit_Calibration_Audit.csv")
    audit = audit[(audit["amplicon"] == "leray_313") & (audit["calibration"] == "crossfit5")]
    for r in RANKS:
        assert crossed.thresholds[r]["tau"] == audit.loc[audit["rank"] == r, "tau"].item()
