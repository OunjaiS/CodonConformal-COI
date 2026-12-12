"""Protocol A cross-fitting audit: does in-sample calibration explain the FDR excess?

The published calibrator fits the logistic model (Eq. 7) and the Beta-posterior thresholds (Eq. 8) on the same
calibration split, so calibration probabilities are in-sample. This audit keeps every feature, constant and
split of Table 2 and changes only how calibration probabilities are produced:
  1. in_sample   - published procedure (reproduces the CodonConformal-COI rows of Table 2),
  2. crossfit5   - 5-fold out-of-fold probabilities, folds grouped by genus so that no genus is in both the
                   fitting and the scored fold; thresholds from the out-of-fold probabilities, test
                   probabilities from the model fitted on the whole calibration split,
  3. split_half  - logistic fitted on half of the calibration genera, thresholds on the other half
                   (test probabilities from the half-fit model).
Output: outputs/tables/V11_CrossFit_Calibration_Audit.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.lib.data.amplicon_slicer import translate_table5_safe  # noqa: E402
from experiments.lib.evaluation.conformal_hierarchy import compute_rank_metrics  # noqa: E402
from experiments.lib.models.rdp_uchime_baselines import RDPNaiveBayes8mer  # noqa: E402
from experiments.run_v3_benchmark import (  # noqa: E402
    RANKS_V3,
    assign_hierarchically_v3,
    calibrate_beta_ucb_fdr_threshold,
    extract_codon_and_foundation_features,
    fit_coleoptera_pssm,
    precompute_biophysical_sim_matrices,
    pssm_blind_anchor_batch,
)

ALPHA, CONF = 0.05, 0.85
N_FOLDS = 5


def hybrid_features(r, cal_preds, cal_feats, tst_preds, tst_feats, cal_rdp, tst_rdp):
    """Same feature matrix and genus/family 8-mer swap as fit_codon_conformal_hybrid (run_v3b)."""
    cp_arr = np.array(cal_preds[r], dtype=object)
    tp_arr = np.array(tst_preds[r], dtype=object)
    agree_c = (cp_arr == cal_rdp[r].to_numpy()).astype(np.float64)[:, None]
    agree_t = (tp_arr == tst_rdp[r].to_numpy()).astype(np.float64)[:, None]
    fc = np.hstack([cal_feats[r], cal_rdp[f"{r}_conf"].to_numpy()[:, None], agree_c])
    ft = np.hstack([tst_feats[r], tst_rdp[f"{r}_conf"].to_numpy()[:, None], agree_t])
    if r in ("genus", "family"):
        sw_c = (cal_feats[r][:, 5] < 0.015) & (cal_rdp[f"{r}_conf"].to_numpy() >= 0.85)
        sw_t = (tst_feats[r][:, 5] < 0.015) & (tst_rdp[f"{r}_conf"].to_numpy() >= 0.85)
        cp_arr = np.where(sw_c, cal_rdp[r].to_numpy(), cp_arr)
        tp_arr = np.where(sw_t, tst_rdp[r].to_numpy(), tp_arr)
    return fc, ft, cp_arr, tp_arr


def fit_lr(X, y):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=400, random_state=2026).fit(sc.transform(X), y.astype(int))
    return lambda Z: lr.predict_proba(sc.transform(Z))[:, 1]


def calibrated_probs(mode, fc, ft, y, groups):
    """Returns (calibration probabilities used for thresholds, their labels, test probabilities)."""
    if mode == "in_sample":
        f = fit_lr(fc, y)
        return f(fc), y, f(ft)
    if mode == "crossfit5":
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=N_FOLDS).split(fc, y, groups):
            oof[te] = fit_lr(fc[tr], y[tr])(fc[te])
        return oof, y, fit_lr(fc, y)(ft)
    if mode == "split_half":
        ug = np.array(sorted(set(groups)))
        rng = np.random.default_rng(2026)
        half = set(rng.choice(ug, size=len(ug) // 2, replace=False))
        a = np.array([g in half for g in groups])
        f = fit_lr(fc[a], y[a])
        return f(fc[~a]), y[~a], f(ft)
    raise ValueError(mode)


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_a = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    tst_a = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)
    pssm_a, _, _ = fit_coleoptera_pssm(ref_a)
    ref_taxa = {r: set(ref_a[r]) for r in RANKS_V3}
    cal_in = {r: cal_a[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_V3}
    tst_in = {r: tst_a[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_V3}
    ref_nt = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)
    ref_aa = np.array([np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)
    rdp = RDPNaiveBayes8mer().fit(ref_a, seq_col="folmer_658")
    groups = cal_a["genus"].to_numpy()

    rows = []
    for amp in ("folmer_658", "bf3_br2_418", "leray_313"):
        _, cq, ca, _, _ = pssm_blind_anchor_batch(cal_a[amp].tolist(), pssm_a)
        _, tq, ta, _, _ = pssm_blind_anchor_batch(tst_a[amp].tolist(), pssm_a)
        cs = precompute_biophysical_sim_matrices(ref_nt, ref_aa, cq, ca)
        ts = precompute_biophysical_sim_matrices(ref_nt, ref_aa, tq, ta)
        cp, cf = extract_codon_and_foundation_features(ref_a, ref_nt, ref_aa, cq, ca, mode="3_CodonConformal_Full_GPUFree", precomputed_sims=cs)
        tp, tf = extract_codon_and_foundation_features(ref_a, ref_nt, ref_aa, tq, ta, mode="3_CodonConformal_Full_GPUFree", precomputed_sims=ts)
        rdp_c = rdp.predict(cal_a[amp].tolist(), n_boot=100, cutoff=None, seed=2026)
        rdp_t = rdp.predict(tst_a[amp].tolist(), n_boot=100, cutoff=None, seed=2026)

        mats = {r: hybrid_features(r, cp, cf, tp, tf, rdp_c, rdp_t) for r in RANKS_V3}
        for mode in ("in_sample", "crossfit5", "split_half"):
            preds, probs, taus = {}, {}, {}
            for r in RANKS_V3:
                fc, ft, cp_arr, tp_arr = mats[r]
                y = cal_in[r] & (cp_arr == cal_a[r].to_numpy())
                pc, yc, pt = calibrated_probs(mode, fc, ft, y, groups)
                taus[r] = calibrate_beta_ucb_fdr_threshold(pc, yc, alpha=ALPHA, conf_level=CONF)
                preds[r], probs[r] = tp_arr.tolist(), pt
            assigned = assign_hierarchically_v3(preds, probs, taus)
            for r in RANKS_V3:
                m = compute_rank_metrics(assigned[r].to_numpy(), tst_a[r].to_numpy(), tst_in[r])
                rows.append({"amplicon": amp, "calibration": mode, "rank": r, "tau": round(float(taus[r]), 4), **m})
                print(f"  [{amp:11s} | {mode:10s} | {r:7s}] tau={taus[r]:.4f} FDR={m['empirical_fdr']:.4f} "
                      f"Rec={m['closed_set_recall']:.4f} H={m['harmonic_h_score']:.4f}", flush=True)

    out = ROOT / "outputs/tables/V11_CrossFit_Calibration_Audit.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
