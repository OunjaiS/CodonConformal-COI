"""Protocol A: Beta-posterior thresholds (Eq. 8) versus Learn-Then-Test thresholds (post-hoc, review round 24).

Why not a full Learn-Then-Test (LTT) rule? This audit keeps every feature, the in-sample logistic calibrator and the
601-quantile threshold grid of Table 2 and changes only the rule that picks the threshold per rank:
  1. beta_posterior      - published rule: lowest threshold whose Beta(FP + 1, TP + 1) 0.85 quantile is <= 0.05
                           (reproduces the CodonConformal-COI rows of Table 2),
  2. ltt_bonferroni      - LTT with a binomial p-value per threshold, P(Binom(n_kept, 0.05) <= FP), rejected at
                           delta / 601 (delta = 0.15, the same 1 - 0.85), lowest rejected threshold,
  3. ltt_fixed_sequence  - the same p-values tested from the highest threshold down at delta, stopping at the first
                           non-rejection (no multiplicity correction needed for a pre-ordered sequence).
Thresholds keeping fewer than 10 calibration calls are skipped, as in Eq. 8, and so are thresholds keeping too few
calls to be certified even with no error (otherwise the fixed sequence would stop at its first, smallest set);
a rank with no qualifying threshold abstains. Output: outputs/tables/V16_LTT_Threshold_Comparison.csv (Table S11)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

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
from experiments.run_v11_crossfit_calibration_audit import calibrated_probs, hybrid_features  # noqa: E402

ALPHA, CONF = 0.05, 0.85
DELTA = 1.0 - CONF
GRID_SIZE, MIN_CALLS = 601, 10
RULES = ("beta_posterior", "ltt_bonferroni", "ltt_fixed_sequence")


def ltt_threshold(scores: np.ndarray, correct: np.ndarray, rule: str) -> float:
    """LTT threshold on the Eq. 8 grid; above every score (abstain) when none is certified."""
    grid = np.sort(np.unique(np.quantile(scores, np.linspace(0.0, 1.0, GRID_SIZE))))[::-1]
    tau = float(scores.max() + 1e-6)
    level = DELTA / len(grid) if rule == "ltt_bonferroni" else DELTA
    for cand in grid:  # highest threshold first
        kept = scores >= cand
        n_kept = int(kept.sum())
        if n_kept < MIN_CALLS or float(binom.cdf(0, n_kept, ALPHA)) > level:
            continue
        p_value = float(binom.cdf(int((~correct[kept]).sum()), n_kept, ALPHA))
        if p_value <= level:
            tau = float(cand)
        elif rule == "ltt_fixed_sequence":
            break
    return tau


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
    ref_aa = np.array(
        [
            np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8)
            for s in ref_a["folmer_658"]
        ],
        dtype=np.uint8,
    )
    rdp = RDPNaiveBayes8mer().fit(ref_a, seq_col="folmer_658")
    groups = cal_a["genus"].to_numpy()
    published = pd.read_csv(ROOT / "outputs/tables/V11_CrossFit_Calibration_Audit.csv")
    published = published[published["calibration"] == "in_sample"]

    rows = []
    for amp in ("folmer_658", "bf3_br2_418", "leray_313"):
        _, cq, ca, _, _ = pssm_blind_anchor_batch(cal_a[amp].tolist(), pssm_a)
        _, tq, ta, _, _ = pssm_blind_anchor_batch(tst_a[amp].tolist(), pssm_a)
        cs = precompute_biophysical_sim_matrices(ref_nt, ref_aa, cq, ca)
        ts = precompute_biophysical_sim_matrices(ref_nt, ref_aa, tq, ta)
        mode = "3_CodonConformal_Full_GPUFree"
        cp, cf = extract_codon_and_foundation_features(ref_a, ref_nt, ref_aa, cq, ca, mode=mode, precomputed_sims=cs)
        tp, tf = extract_codon_and_foundation_features(ref_a, ref_nt, ref_aa, tq, ta, mode=mode, precomputed_sims=ts)
        rdp_c = rdp.predict(cal_a[amp].tolist(), n_boot=100, cutoff=None, seed=2026)
        rdp_t = rdp.predict(tst_a[amp].tolist(), n_boot=100, cutoff=None, seed=2026)
        mats = {r: hybrid_features(r, cp, cf, tp, tf, rdp_c, rdp_t) for r in RANKS_V3}
        probs_by_rank = {}
        for r in RANKS_V3:
            fc, ft, cp_arr, tp_arr = mats[r]
            y = cal_in[r] & (cp_arr == cal_a[r].to_numpy())
            pc, yc, pt = calibrated_probs("in_sample", fc, ft, y, groups)
            probs_by_rank[r] = (pc, yc, pt, tp_arr)
        for rule in RULES:
            preds, probs, taus = {}, {}, {}
            for r in RANKS_V3:
                pc, yc, pt, tp_arr = probs_by_rank[r]
                if rule == "beta_posterior":
                    taus[r] = calibrate_beta_ucb_fdr_threshold(pc, yc, alpha=ALPHA, conf_level=CONF)
                else:
                    taus[r] = ltt_threshold(pc, yc, rule)
                preds[r], probs[r] = tp_arr.tolist(), pt
            assigned = assign_hierarchically_v3(preds, probs, taus)
            for r in RANKS_V3:
                m = compute_rank_metrics(assigned[r].to_numpy(), tst_a[r].to_numpy(), tst_in[r])
                rows.append({"amplicon": amp, "rule": rule, "rank": r, "tau": round(float(taus[r]), 4), **m})
                if rule == "beta_posterior":
                    pub = published[(published["amplicon"] == amp) & (published["rank"] == r)]
                    assert pub["tau"].item() == rows[-1]["tau"], (amp, r, rows[-1]["tau"])
                    assert pub["harmonic_h_score"].item() == m["harmonic_h_score"], (amp, r)
                print(
                    f"  [{amp:11s} | {rule:18s} | {r:7s}] tau={taus[r]:.4f} cov={m['coverage']:.4f} "
                    f"FDR={m['empirical_fdr']:.4f} Rec={m['closed_set_recall']:.4f} H={m['harmonic_h_score']:.4f}",
                    flush=True,
                )

    out = ROOT / "outputs/tables/V16_LTT_Threshold_Comparison.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
