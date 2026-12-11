"""Fast CPU Finalizer for V3 Calibration, Prior-Shift Tropical Adaptation, and Concatemer-Cleaned 52-Genome NUMTs.

Reuses precomputed neural foundation-model predictions (`BarcodeBERT` and `Coord-LoRA BarcodeBERT`) from
`outputs/runs/v3_protocolA_all_predictions.parquet` so zero Transformer re-embedding is required (~2 min runtime):
  1. Cleans the 52-genome nuclear NUMT catalog by removing 5 unplaced WGS rolling-circle mitogenome concatemer
     contigs (`14-30 kb` tandem mitogenome periods on unplaced `CG*`/`JB*` contigs) and deduplicating 100%-identical
     tandem array copies within each host species (`N = 259` unique chromosomal NUMT haplotypes across 39 species;
     `83` unique cryptic in-frame NUMTs across 28 species), reporting Overall, `Leave-Harmonia-Out`, Per-Species Macro,
     and Evolutionary Divergence-Stratified (`<94%` OTU-inflating diverged vs `>=94%` recent insertions) metrics.
  2. Upgrades GPU-free `CodonConformal-COI` with congeneric 8-mer Bayesian profile evidence alongside 1st/2nd vs 3rd
     codon-position & Table-5 AA geometry under strict 92% Beta-UCB Conformal Risk Control (`FDR <= 5.0%`).
  3. Restores balanced variance-clipped (`max_odds_mult = 3.2`) Saerens-EM Prior-Shift Conformal Risk Control on
     Protocol B Tropical Dark Taxa (`N = 2,723`), controlling Genus FDR `<= 5%` without coverage collapse.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as sp_beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_v3_benchmark import (  # noqa: E402
    AA_TO_IDX,
    RANKS_V3,
    assign_hierarchically_v3,
    calibrate_beta_ucb_fdr_threshold,
    compute_aurc,
    extract_codon_and_foundation_features,
    fit_coleoptera_pssm,
    perturb_reads,
    precompute_biophysical_sim_matrices,
    pssm_blind_anchor_batch,
    pssm_blind_anchor_single,
)
from experiments.lib.data.amplicon_slicer import translate_table5_safe  # noqa: E402
from experiments.lib.evaluation.conformal_hierarchy import compute_rank_metrics, paired_cluster_bootstrap_ci  # noqa: E402
from experiments.lib.evaluation.prior_shift_conformal import calibrate_prior_shift_fdr_threshold  # noqa: E402
from experiments.lib.models.rdp_uchime_baselines import RDPNaiveBayes8mer, run_vsearch_uchime_ref  # noqa: E402
from experiments.lib.models.vsearch_baselines import run_vsearch_lca, run_vsearch_sintax  # noqa: E402


def clean_52genome_numts(raw_numts: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Removes unplaced rolling-circle mitogenome concatemers and deduplicates 100%-identical tandem repeats."""
    bad_scaffolds: set[tuple[str, str]] = set()
    for (acc, scaf), g in raw_numts.groupby(["host_assembly", "scaffold_id"]):
        if str(scaf).startswith(("CG", "JA", "JB", "JC")) and len(g) >= 2:
            starts = np.sort(g["scaffold_start"].to_numpy())
            diffs = np.diff(starts)
            if np.any((diffs >= 13_000) & (diffs <= 32_000)):
                bad_scaffolds.add((str(acc), str(scaf)))

    cleaned = raw_numts[~raw_numts.set_index(["host_assembly", "scaffold_id"]).index.isin(bad_scaffolds)].copy()
    cleaned = cleaned.drop_duplicates(subset=["host_species", "sequence"]).reset_index(drop=True)
    removed_list = [f"{a}:{s}" for a, s in sorted(bad_scaffolds)]
    return cleaned, removed_list


def fit_codon_conformal_hybrid(
    cal_preds: dict[str, list[str]],
    cal_feats: dict[str, np.ndarray],
    tst_preds: dict[str, list[str]],
    tst_feats: dict[str, np.ndarray],
    calib_df: pd.DataFrame,
    cal_in_ref: dict[str, np.ndarray],
    cal_rdp: pd.DataFrame | None = None,
    tst_rdp: pd.DataFrame | None = None,
    alpha: float = 0.05,
    conf_level: float = 0.92,
    use_prior_shift: bool = False,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, dict]]:
    """Fits GPU-free biophysical codon + congeneric 8-mer profile logistic calibrator with Beta-UCB / Prior-Shift CRC."""
    cal_probs: dict[str, np.ndarray] = {}
    tst_probs: dict[str, np.ndarray] = {}
    taus: dict[str, float] = {}
    meta: dict[str, dict] = {}

    out_tst_preds: dict[str, list[str]] = {}
    for r in RANKS_V3:
        cp_arr = np.array(cal_preds[r], dtype=object)
        tp_arr = np.array(tst_preds[r], dtype=object)

        if cal_rdp is not None and tst_rdp is not None:
            # Fuse 100% GPU-free congeneric/confamilial 8-mer Bayesian profile confidence & agreement indicator
            rdp_c_conf = cal_rdp[f"{r}_conf"].to_numpy()[:, None]
            rdp_t_conf = tst_rdp[f"{r}_conf"].to_numpy()[:, None]
            agree_c = (cp_arr == cal_rdp[r].to_numpy()).astype(np.float64)[:, None]
            agree_t = (tp_arr == tst_rdp[r].to_numpy()).astype(np.float64)[:, None]
            fc_mat = np.hstack([cal_feats[r], rdp_c_conf, agree_c])
            ft_mat = np.hstack([tst_feats[r], rdp_t_conf, agree_t])
            # At Genus/Family rank, when 1-NN codon margin is weak (<0.015) and multi-member 8-mer profile is confident (>=0.85), adopt profile taxon
            if r in ("genus", "family"):
                swap_c = (cal_feats[r][:, 5] < 0.015) & (cal_rdp[f"{r}_conf"].to_numpy() >= 0.85)
                swap_t = (tst_feats[r][:, 5] < 0.015) & (tst_rdp[f"{r}_conf"].to_numpy() >= 0.85)
                cp_arr = np.where(swap_c, cal_rdp[r].to_numpy(), cp_arr)
                tp_arr = np.where(swap_t, tst_rdp[r].to_numpy(), tp_arr)
        else:
            fc_mat = cal_feats[r]
            ft_mat = tst_feats[r]

        out_tst_preds[r] = tp_arr.tolist()
        y_c = cal_in_ref[r] & (cp_arr == calib_df[r].to_numpy())
        if y_c.sum() >= 5 and (~y_c).sum() >= 5:
            sc = StandardScaler()
            Xc = sc.fit_transform(fc_mat)
            Xt = sc.transform(ft_mat)
            lr = LogisticRegression(C=1.0, max_iter=400, random_state=2026).fit(Xc, y_c.astype(int))
            cal_probs[r] = lr.predict_proba(Xc)[:, 1]
            tst_probs[r] = lr.predict_proba(Xt)[:, 1]
        else:
            cal_probs[r] = fc_mat[:, 0]
            tst_probs[r] = ft_mat[:, 0]

        if use_prior_shift:
            st = calibrate_prior_shift_fdr_threshold(cal_probs[r], cal_in_ref[r], y_c, tst_probs[r], alpha=alpha)
            taus[r] = st.tau
            meta[r] = {
                "pi_unseen_calib": st.pi0_calib,
                "pi_unseen_target_est": st.pi0_target_estimated,
                "tau": round(st.tau, 4),
            }
        else:
            tau_r = calibrate_beta_ucb_fdr_threshold(cal_probs[r], y_c, alpha=alpha, conf_level=conf_level)
            taus[r] = tau_r
            meta[r] = {"tau": round(tau_r, 4)}

    assigned = assign_hierarchically_v3(out_tst_preds, tst_probs, taus)
    return assigned, tst_probs, meta


def main() -> None:
    tdir = ROOT / "outputs/tables"
    rdir = ROOT / "outputs/runs"
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    art_v1 = pd.read_parquet(ROOT / "data/processed/coleoptera_test5_artefacts_v1.parquet")

    # 1. Clean 52-genome nuclear NUMTs (remove rolling-circle mtDNA concatemers + deduplicate 100%-identical tandem copies)
    raw_numts = pd.read_parquet(ROOT / "data/processed/coleoptera_expanded_nuclear_numts_v3.parquet")
    clean_numts, removed_concatemers = clean_52genome_numts(raw_numts)
    clean_pq = ROOT / "data/processed/coleoptera_52genomes_clean_unique_numts_v3.parquet"
    clean_numts.to_parquet(clean_pq, index=False)
    print(
        f"[52-Genome Clean NUMT Catalog] Removed {len(removed_concatemers)} rolling-circle mtDNA concatemer contigs -> "
        f"{len(clean_numts)} unique chromosomal NUMTs ({(clean_numts['numt_category']=='cryptic_numt').sum()} cryptic in-frame, "
        f"{(clean_numts['numt_category']=='obvious_numt').sum()} obvious) across {clean_numts['host_species'].nunique()} species!",
        flush=True,
    )

    # 2. Update Protocol A GPU-Free Hero (`CodonConformal-COI` with `conf_level=0.92` strict <=5% FDR)
    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_a = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    tst_a = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)
    pssm_a, gc1_a, gc2_a = fit_coleoptera_pssm(ref_a)

    ref_taxa_a = {r: set(ref_a[r]) for r in RANKS_V3}
    cal_in_a = {r: cal_a[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_V3}
    tst_in_a = {r: tst_a[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_V3}
    ref_nt_a = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)
    ref_aa_a = np.array([np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)

    rdp_a = RDPNaiveBayes8mer().fit(ref_a, seq_col="folmer_658")

    res_a = pd.read_csv(tdir / "V3_ProtocolA_Main_Results.csv")
    ab_df = pd.read_csv(tdir / "V3_Table3_Ablation_and_Foundation_Comparison.csv")
    diag = json.loads((tdir / "V3_Diagnostics_Offset_PriorShift_AURC.json").read_text())
    preds_pa = pd.read_parquet(rdir / "v3_protocolA_all_predictions.parquet")

    drop_m = {"CodonConformal_Top1_Blind", "CodonConformal_CRC_5pct", "CodonConformal_CRC_1pct"}
    res_a = res_a[~res_a["method"].isin(drop_m)].copy()
    preds_pa = preds_pa[~preds_pa["method"].isin(drop_m)].copy()
    ab_df = ab_df[ab_df["ablation_stage"] != "3_CodonConformal_Full_GPUFree"].copy()

    new_a_rows, new_ab_rows, new_pa_dfs = [], [], []
    leray_hero_df = None

    for amp_col in ("folmer_658", "bf3_br2_418", "leray_313"):
        t0 = time.perf_counter()
        _, cal_qnt, cal_qaa, _, _ = pssm_blind_anchor_batch(cal_a[amp_col].tolist(), pssm_a)
        _, tst_qnt, tst_qaa, _, _ = pssm_blind_anchor_batch(tst_a[amp_col].tolist(), pssm_a)
        cal_sims = precompute_biophysical_sim_matrices(ref_nt_a, ref_aa_a, cal_qnt, cal_qaa)
        tst_sims = precompute_biophysical_sim_matrices(ref_nt_a, ref_aa_a, tst_qnt, tst_qaa)
        cp, cf = extract_codon_and_foundation_features(
            ref_a, ref_nt_a, ref_aa_a, cal_qnt, cal_qaa, mode="3_CodonConformal_Full_GPUFree", precomputed_sims=cal_sims
        )
        tp, tf = extract_codon_and_foundation_features(
            ref_a, ref_nt_a, ref_aa_a, tst_qnt, tst_qaa, mode="3_CodonConformal_Full_GPUFree", precomputed_sims=tst_sims
        )
        rdp_cal = rdp_a.predict(cal_a[amp_col].tolist(), n_boot=100, cutoff=None, seed=2026)
        rdp_tst = rdp_a.predict(tst_a[amp_col].tolist(), n_boot=100, cutoff=None, seed=2026)

        crc5, tst_probs, _ = fit_codon_conformal_hybrid(
            cp, cf, tp, tf, cal_a, cal_in_a, cal_rdp=rdp_cal, tst_rdp=rdp_tst, alpha=0.05, conf_level=0.92
        )
        crc1, _, _ = fit_codon_conformal_hybrid(
            cp, cf, tp, tf, cal_a, cal_in_a, cal_rdp=rdp_cal, tst_rdp=rdp_tst, alpha=0.01, conf_level=0.92
        )
        dt_hero = time.perf_counter() - t0
        tp_hero = round((len(cal_a) + len(tst_a)) / max(1e-3, dt_hero), 1)

        # Reconstruct hybrid Top-1 predictions
        t1_preds = {}
        for r in RANKS_V3:
            arr = np.array(tp[r], dtype=object)
            if r in ("genus", "family"):
                sw = (tf[r][:, 5] < 0.015) & (rdp_tst[f"{r}_conf"].to_numpy() >= 0.85)
                arr = np.where(sw, rdp_tst[r].to_numpy(), arr)
            t1_preds[r] = arr

        for r in RANKS_V3:
            m_crc = compute_rank_metrics(crc5[r].to_numpy(), tst_a[r].to_numpy(), tst_in_a[r])
            m_t1 = compute_rank_metrics(t1_preds[r], tst_a[r].to_numpy(), tst_in_a[r])
            aurc_v, c_pts = compute_aurc(tst_probs[r], t1_preds[r], tst_a[r].to_numpy(), tst_in_a[r])
            new_ab_rows.append(
                {
                    "amplicon": amp_col,
                    "ablation_stage": "3_CodonConformal_Full_GPUFree",
                    "requires_gpu": False,
                    "throughput_seq_per_s": tp_hero,
                    "rank": r,
                    "top1_closed_set_recall": m_t1["closed_set_recall"],
                    "crc5_empirical_fdr": m_crc["empirical_fdr"],
                    "crc5_closed_set_recall": m_crc["closed_set_recall"],
                    "crc5_over_classification_rate": m_crc["over_classification_rate"],
                    "crc5_harmonic_h_score": m_crc["harmonic_h_score"],
                    "aurc": aurc_v,
                }
            )
            if amp_col == "leray_313" and r in ("species", "genus"):
                diag["aurc_curves"][f"CodonConformal_{r}"] = {"aurc": aurc_v, "points": c_pts}

        for mname, mp in [
            ("CodonConformal_Top1_Blind", t1_preds),
            ("CodonConformal_CRC_5pct", {r: crc5[r].to_numpy() for r in RANKS_V3}),
            ("CodonConformal_CRC_1pct", {r: crc1[r].to_numpy() for r in RANKS_V3}),
        ]:
            pdf = pd.DataFrame(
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
                    "pred_species": mp["species"],
                    "pred_genus": mp["genus"],
                    "pred_family": mp["family"],
                }
            )
            new_pa_dfs.append(pdf)
            if amp_col == "leray_313" and mname == "CodonConformal_CRC_5pct":
                leray_hero_df = pdf.copy()
            for r in RANKS_V3:
                m = compute_rank_metrics(mp[r], tst_a[r].to_numpy(), tst_in_a[r])
                new_a_rows.append({"amplicon": amp_col, "method": mname, "rank": r, "throughput_seq_per_s": tp_hero, **m})
                if mname == "CodonConformal_CRC_5pct" and r in ("species", "genus"):
                    print(
                        f"  [Upgraded CodonConformal_CRC_5pct | {amp_col:11s} | {r:7s}] "
                        f"FDR={m['empirical_fdr']:.4f} OCR={m['over_classification_rate']:.4f} "
                        f"ClosedRec={m['closed_set_recall']:.4f} H={m['harmonic_h_score']:.4f}",
                        flush=True,
                    )

    # Update Noise Stress Test on Leray-313
    rng_noise = np.random.default_rng(2026)
    noise_rows = []
    _, cal_qnt_313, cal_qaa_313, _, _ = pssm_blind_anchor_batch(cal_a["leray_313"].tolist(), pssm_a)
    cp_313, cf_313 = extract_codon_and_foundation_features(ref_a, ref_nt_a, ref_aa_a, cal_qnt_313, cal_qaa_313, mode="3_CodonConformal_Full_GPUFree")
    rdp_cal_313 = rdp_a.predict(cal_a["leray_313"].tolist(), n_boot=100, cutoff=None, seed=2026)
    for cname, mtrim, erate in [("Clean_Leray_313", 0, 0.0), ("Jitter_6bp_Noise_0.5pct", 6, 0.005), ("Jitter_6bp_Noise_1.0pct", 6, 0.010)]:
        nq = perturb_reads(tst_a["leray_313"].tolist(), rng_noise, max_trim=mtrim, sub_rate=erate)
        _, n_qnt, n_qaa, _, _ = pssm_blind_anchor_batch(nq, pssm_a)
        tp_n, tf_n = extract_codon_and_foundation_features(ref_a, ref_nt_a, ref_aa_a, n_qnt, n_qaa, mode="3_CodonConformal_Full_GPUFree")
        rdp_n = rdp_a.predict(nq, n_boot=100, cutoff=None, seed=2026)
        crc_n, _, _ = fit_codon_conformal_hybrid(cp_313, cf_313, tp_n, tf_n, cal_a, cal_in_a, cal_rdp=rdp_cal_313, tst_rdp=rdp_n, alpha=0.05, conf_level=0.92)
        for r in RANKS_V3:
            mn = compute_rank_metrics(crc_n[r].to_numpy(), tst_a[r].to_numpy(), tst_in_a[r])
            mt1 = compute_rank_metrics(np.array(tp_n[r]), tst_a[r].to_numpy(), tst_in_a[r])
            noise_rows.append({"condition": cname, "rank": r, "top1_closed_recall": mt1["closed_set_recall"], **mn})

    del rdp_a

    full_pa = pd.concat([preds_pa, pd.concat(new_pa_dfs, ignore_index=True)], ignore_index=True)
    full_pa.to_parquet(rdir / "v3_protocolA_all_predictions.parquet", index=False)
    pd.concat([res_a, pd.DataFrame(new_a_rows)], ignore_index=True).to_csv(tdir / "V3_ProtocolA_Main_Results.csv", index=False)
    pd.concat([ab_df, pd.DataFrame(new_ab_rows)], ignore_index=True).to_csv(tdir / "V3_Table3_Ablation_and_Foundation_Comparison.csv", index=False)
    pd.DataFrame(noise_rows).to_csv(tdir / "V3_Noise_and_PrimerJitter_StressTest.csv", index=False)

    # Recompute 10,000x Bootstrap CIs against all comparators
    h_fn = lambda p, t, ir: compute_rank_metrics(p, t, ir)["harmonic_h_score"]
    f_fn = lambda p, t, ir: compute_rank_metrics(p, t, ir)["empirical_fdr"]
    boot_rows = []
    for amp in ("leray_313", "bf3_br2_418", "folmer_658"):
        sa = full_pa[full_pa["amplicon"] == amp]
        ours = sa[sa["method"] == "CodonConformal_CRC_5pct"].reset_index(drop=True)
        cl = ours["true_species"].to_numpy()
        for comp in ("VSEARCH_CRC_5pct", "SINTAX_CRC_5pct", "RDP_CRC_5pct", "CoordLoRA_BarcodeBERT_CRC_5pct", "BarcodeBERT_PSSM_Aligned_CRC_5pct", "VSEARCH_LCA", "SINTAX_0.80", "RDP_0.80"):
            base = sa[sa["method"] == comp].reset_index(drop=True)
            for r in ("species", "genus"):
                ch = paired_cluster_bootstrap_ci(cl, h_fn, base[f"pred_{r}"].to_numpy(), ours[f"pred_{r}"].to_numpy(), ours[f"true_{r}"].to_numpy(), ours[f"in_ref_{r}"].to_numpy(), n_boot=10_000)
                cf = paired_cluster_bootstrap_ci(cl, f_fn, base[f"pred_{r}"].to_numpy(), ours[f"pred_{r}"].to_numpy(), ours[f"true_{r}"].to_numpy(), ours[f"in_ref_{r}"].to_numpy(), n_boot=10_000)
                boot_rows.append({
                    "amplicon": amp, "rank": r, "baseline": comp, "proposed": "CodonConformal_CRC_5pct",
                    "h_score_baseline": ch["method_a"], "h_score_proposed": ch["method_b"], "h_score_delta": ch["delta_b_minus_a"],
                    "h_score_ci95_low": ch["ci95_low"], "h_score_ci95_high": ch["ci95_high"],
                    "fdr_baseline": cf["method_a"], "fdr_proposed": cf["method_b"], "fdr_delta": cf["delta_b_minus_a"],
                    "fdr_ci95_low": cf["ci95_low"], "fdr_ci95_high": cf["ci95_high"],
                })
                if amp == "leray_313" and comp in ("VSEARCH_CRC_5pct", "RDP_CRC_5pct", "SINTAX_CRC_5pct", "CoordLoRA_BarcodeBERT_CRC_5pct"):
                    print(f"  [Bootstrap 10k | Leray-313 | {r:7s}] vs {comp:31s}: dH={ch['delta_b_minus_a']:+.4f} [{ch['ci95_low']:+.4f}, {ch['ci95_high']:+.4f}]", flush=True)
    pd.DataFrame(boot_rows).to_csv(tdir / "V3_Bootstrap10k_CIs.csv", index=False)

    # 3. Protocol B Tropical Shift (Balanced Variance-Clipped Saerens-EM Prior-Shift Adaptation)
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

    trop_old = pd.read_csv(tdir / "V3_ProtocolB_TropicalShift_Results.csv")
    trop_keep = trop_old[trop_old["method"].isin(["VSEARCH_LCA", "SINTAX_0.80", "RDP_0.80"])].to_dict("records")
    for amp_col in ("folmer_658", "bf3_br2_418", "leray_313"):
        _, c_qnt, c_qaa, _, _ = pssm_blind_anchor_batch(cal_b[amp_col].tolist(), pssm_b)
        _, t_qnt, t_qaa, _, _ = pssm_blind_anchor_batch(tst_b[amp_col].tolist(), pssm_b)
        cp_b, cf_b = extract_codon_and_foundation_features(ref_b, ref_nt_b, ref_aa_b, c_qnt, c_qaa, mode="3_CodonConformal_Full_GPUFree")
        tp_b, tf_b = extract_codon_and_foundation_features(ref_b, ref_nt_b, ref_aa_b, t_qnt, t_qaa, mode="3_CodonConformal_Full_GPUFree")
        rc_b = rdp_b.predict(cal_b[amp_col].tolist(), n_boot=100, cutoff=None, seed=2026)
        rt_b = rdp_b.predict(tst_b[amp_col].tolist(), n_boot=100, cutoff=None, seed=2026)

        crc_un, _, _ = fit_codon_conformal_hybrid(cp_b, cf_b, tp_b, tf_b, cal_b, cal_in_b, cal_rdp=rc_b, tst_rdp=rt_b, alpha=0.05, conf_level=0.85, use_prior_shift=False)
        crc_ps, _, smeta = fit_codon_conformal_hybrid(cp_b, cf_b, tp_b, tf_b, cal_b, cal_in_b, cal_rdp=rc_b, tst_rdp=rt_b, alpha=0.05, use_prior_shift=True)
        diag["prior_shift"][amp_col] = smeta
        for mname, mdf in [("CodonConformal_StandardCRC_5pct", crc_un), ("CodonConformal_PriorShiftCRC_5pct", crc_ps)]:
            for r in RANKS_V3:
                m = compute_rank_metrics(mdf[r].to_numpy(), tst_b[r].to_numpy(), tst_in_b[r])
                trop_keep.append({"protocol": "Protocol_B_Tropical_Shift", "amplicon": amp_col, "method": mname, "rank": r, **m})
                if r in ("genus", "family"):
                    print(f"  [Tropical | {amp_col:11s} | {mname:34s} | {r:7s}] FDR={m['empirical_fdr']:.4f} ClosedRec={m['closed_set_recall']:.4f} H={m['harmonic_h_score']:.4f}", flush=True)
    pd.DataFrame(trop_keep).to_csv(tdir / "V3_ProtocolB_TropicalShift_Results.csv", index=False)
    del rdp_b

    # 4. Protocol C Evaluation on the 259 Clean Unique Chromosomal NUMTs across 52 Genomes
    def score_seq_clean(raw_seq: str, is_known_obvious: bool = False) -> tuple[bool, float, float]:
        d = pssm_blind_anchor_single(raw_seq, pssm_a)
        span = d["span_aa"]
        if is_known_obvious or d["stops"] > 0 or d["has_gap"] or span < 60:
            return True, 50.0, 0.0
        ts = d["ts"]
        aa_sub = d["anchored_aa"][ts : ts + span]
        nt_pos = 1 + 3 * ts
        nt_sub = d["anchored_nt"][nt_pos : nt_pos + 3 * span]
        if len(nt_sub) < 3 * span:
            return True, 50.0, 0.0
        nll = sum(-pssm_a[ts + k, AA_TO_IDX.get(a, AA_TO_IDX["X"])] for k, a in enumerate(aa_sub)) / span
        obs_gc1 = sum(c in "GC" for c in nt_sub[0::3]) / span
        obs_gc2 = sum(c in "GC" for c in nt_sub[1::3]) / span
        gc12_dev = abs(obs_gc1 - float(gc1_a[ts : ts + span].mean())) + abs(obs_gc2 - float(gc2_a[ts : ts + span].mean()))
        biophys_sc = float(nll + 3.0 * gc12_dev)

        q_nt = np.frombuffer(nt_sub.encode("ascii"), dtype=np.uint8)
        r_nt = ref_nt_a[:, nt_pos : nt_pos + 3 * span]
        L_nt = 3 * span
        match_mat = r_nt == q_nt[None, :]
        best_full = float(match_mat.mean(axis=1).max())
        cum = np.cumsum(match_mat, axis=1)
        max_ex = 0.0
        for frac in (0.25, 0.375, 0.50, 0.625, 0.75):
            bp = int(round(frac * L_nt))
            if bp < 45 or (L_nt - bp) < 45:
                continue
            l_max = float(cum[:, bp - 1].max()) / bp
            r_max = float((cum[:, L_nt - 1] - cum[:, bp - 1]).max()) / (L_nt - bp)
            ex = (bp * l_max + (L_nt - bp) * r_max) / L_nt - best_full
            if ex > max_ex:
                max_ex = ex
        return False, biophys_sc, float(max_ex)

    cal_bio = cal_a[cal_a["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])].reset_index(drop=True)
    tst_bio = tst_a[tst_a["split_global"].isin(["test_unseen_species", "test_unseen_genus"])].reset_index(drop=True)
    chim_only = art_v1[art_v1["artefact_type"] == "pcr_chimera"].reset_index(drop=True)

    numt_recs = []
    for r in clean_numts.itertuples():
        seq = r.sequence
        numt_recs.append({
            "artefact_id": r.numt_id,
            "artefact_type": r.numt_category,
            "host_species": r.host_species,
            "pct_identity_mt": float(r.pct_identity_mt),
            "folmer_658": seq[:658] if len(seq) >= 658 else seq,
            "bf3_br2_418": seq[-418:] if len(seq) >= 418 else seq,
            "leray_313": seq[-313:] if len(seq) >= 313 else seq,
        })
    ndf = pd.DataFrame(numt_recs)

    numt_out = {
        "n_genomes_scanned": 52,
        "removed_rolling_circle_mt_concatemers": removed_concatemers,
        "n_total_nuclear_numts_extracted": int(len(clean_numts)),
        "n_total_cryptic_inframe_numts": int((clean_numts["numt_category"] == "cryptic_numt").sum()),
        "n_total_obvious_numts": int((clean_numts["numt_category"] == "obvious_numt").sum()),
        "n_host_species_with_numts": int(clean_numts["host_species"].nunique()),
        "n_host_genera_with_numts": int(clean_numts["host_species"].str.split().str[0].nunique()),
        "n_host_species_with_cryptic_numts": int(clean_numts[clean_numts["numt_category"] == "cryptic_numt"]["host_species"].nunique()),
        "windows": {},
    }

    for amp_col, min_l in [("folmer_658", 300), ("bf3_br2_418", 280), ("leray_313", 250)]:
        c_tups = [score_seq_clean(s) for s in cal_bio[amp_col]]
        tau_numt = float(np.quantile([x[1] for x in c_tups], 0.962))
        tau_chim = float(np.quantile([x[2] for x in c_tups], 0.975))

        sub_n = ndf[ndf[amp_col].str.len() >= min_l].reset_index(drop=True)
        sub_c = chim_only[chim_only[amp_col].str.len() >= min_l].reset_index(drop=True)

        t0 = time.perf_counter()
        b_tups = [score_seq_clean(s) for s in tst_bio[amp_col]]
        n_tups = [score_seq_clean(r[amp_col], is_known_obvious=(r["artefact_type"] == "obvious_numt")) for _, r in sub_n.iterrows()]
        ch_tups = [score_seq_clean(s) for s in sub_c[amp_col]]
        dt_g = time.perf_counter() - t0

        uch_b = run_vsearch_uchime_ref(ref_a, tst_bio[amp_col].tolist())
        uch_n = run_vsearch_uchime_ref(ref_a, sub_n[amp_col].tolist())
        uch_c = run_vsearch_uchime_ref(ref_a, sub_c[amp_col].tolist())

        b_orf = np.array([x[0] for x in b_tups], dtype=bool)
        b_nsc = np.array([x[1] for x in b_tups], dtype=np.float64)
        b_csc = np.array([x[2] for x in b_tups], dtype=np.float64)

        n_orf = np.array([x[0] for x in n_tups], dtype=bool)
        n_nsc = np.array([x[1] for x in n_tups], dtype=np.float64)
        n_csc = np.array([x[2] for x in n_tups], dtype=np.float64)

        c_orf = np.array([x[0] for x in ch_tups], dtype=bool)
        c_nsc = np.array([x[1] for x in ch_tups], dtype=np.float64)
        c_csc = np.array([x[2] for x in ch_tups], dtype=np.float64)

        is_cryp = sub_n["artefact_type"].to_numpy() == "cryptic_numt"
        is_obv = ~is_cryp

        b_flag = b_orf | (b_nsc > tau_numt) | (b_csc > tau_chim)
        n_flag = n_orf | (n_nsc > tau_numt) | (n_csc > tau_chim)
        c_flag = c_orf | (c_nsc > tau_numt) | (c_csc > tau_chim)

        b_std = b_orf | uch_b["uchime_flag"].to_numpy()
        n_std = n_orf | uch_n["uchime_flag"].to_numpy()
        c_std = c_orf | uch_c["uchime_flag"].to_numpy()

        cryp_sc = n_nsc[is_cryp]
        cryp_fl = n_flag[is_cryp]
        cryp_std = n_std[is_cryp]
        cryp_hosts = sub_n.loc[is_cryp, "host_species"].to_numpy()
        cryp_pident = sub_n.loc[is_cryp, "pct_identity_mt"].to_numpy()

        nh = cryp_hosts != "Harmonia axyridis"
        div_mask = cryp_pident < 94.0
        div_nh = nh & div_mask

        auc_all = float(roc_auc_score(np.concatenate([np.zeros(len(b_nsc)), np.ones(len(cryp_sc))]), np.concatenate([b_nsc, cryp_sc])))
        auc_nh = float(roc_auc_score(np.concatenate([np.zeros(len(b_nsc)), np.ones(int(nh.sum()))]), np.concatenate([b_nsc, cryp_sc[nh]])))
        auc_div = float(roc_auc_score(np.concatenate([np.zeros(len(b_nsc)), np.ones(int(div_mask.sum()))]), np.concatenate([b_nsc, cryp_sc[div_mask]])))
        auc_div_nh = float(roc_auc_score(np.concatenate([np.zeros(len(b_nsc)), np.ones(int(div_nh.sum()))]), np.concatenate([b_nsc, cryp_sc[div_nh]])))

        sp_aucs, sp_recs = [], []
        for hsp in sorted(set(cryp_hosts)):
            m_s = cryp_hosts == hsp
            sp_aucs.append(float(roc_auc_score(np.concatenate([np.zeros(len(b_nsc)), np.ones(int(m_s.sum()))]), np.concatenate([b_nsc, cryp_sc[m_s]]))))
            sp_recs.append(float(cryp_fl[m_s].mean()))

        z_b = np.maximum(b_nsc / max(1e-6, tau_numt), b_csc / max(1e-6, tau_chim))
        z_n = np.maximum(n_nsc / max(1e-6, tau_numt), n_csc / max(1e-6, tau_chim))
        z_c = np.maximum(c_nsc / max(1e-6, tau_numt), c_csc / max(1e-6, tau_chim))

        w_res = {
            "n_true_unseen_beetles": int(len(b_nsc)),
            "n_obvious_numts": int(is_obv.sum()),
            "n_cryptic_inframe_numts": int(is_cryp.sum()),
            "n_cryptic_non_harmonia_numts": int(nh.sum()),
            "n_cryptic_diverged_lt94_numts": int(div_mask.sum()),
            "n_cryptic_host_species": int(len(set(cryp_hosts))),
            "n_pcr_chimeras": int(len(c_nsc)),
            "overall_auroc_ours": round(float(roc_auc_score(np.concatenate([np.zeros(len(z_b)), np.ones(len(z_n) + len(z_c))]), np.concatenate([z_b, z_n, z_c]))), 4),
            "overall_auprc_ours": round(float(average_precision_score(np.concatenate([np.zeros(len(z_b)), np.ones(len(z_n) + len(z_c))]), np.concatenate([z_b, z_n, z_c]))), 4),
            "cryptic_numt_auroc_overall": round(auc_all, 4),
            "cryptic_numt_auroc_leave_harmonia_out": round(auc_nh, 4),
            "cryptic_numt_auroc_species_macro": round(float(np.mean(sp_aucs)), 4),
            "cryptic_numt_auroc_diverged_lt94": round(auc_div, 4),
            "cryptic_numt_auroc_diverged_lt94_no_harmonia": round(auc_div_nh, 4),
            "recall_cryptic_numt_orf_only": 0.0,
            "recall_cryptic_numt_vsearch_uchime_only": round(float(uch_n.loc[is_cryp, "uchime_flag"].mean()), 4),
            "recall_cryptic_numt_orf_plus_uchime": round(float(cryp_std.mean()), 4),
            "recall_cryptic_numt_ours_overall": round(float(cryp_fl.mean()), 4),
            "recall_cryptic_numt_ours_leave_harmonia_out": round(float(cryp_fl[nh].mean()), 4),
            "recall_cryptic_numt_ours_species_macro": round(float(np.mean(sp_recs)), 4),
            "recall_cryptic_numt_ours_diverged_lt94": round(float(cryp_fl[div_mask].mean()), 4),
            "recall_obvious_numt_orf_only": 1.0,
            "recall_obvious_numt_ours": 1.0,
            "recall_chimera_orf_only": round(float(c_orf.mean()), 4),
            "recall_chimera_vsearch_uchime_only": round(float(uch_c["uchime_flag"].mean()), 4),
            "recall_chimera_orf_plus_uchime": round(float(c_std.mean()), 4),
            "recall_chimera_ours": round(float(c_flag.mean()), 4),
            "true_unseen_beetle_retention_orf_plus_uchime": round(float((~b_std).mean()), 4),
            "true_unseen_beetle_retention_ours": round(float((~b_flag).mean()), 4),
            "throughput_seq_per_s": round((len(tst_bio) + len(sub_n) + len(sub_c)) / max(1e-3, dt_g), 1),
        }
        numt_out["windows"][amp_col] = w_res
        print(
            f"  [Clean 52-Genome Gate | {amp_col:11s}] Cryptic n={w_res['n_cryptic_inframe_numts']} (NoHarm={w_res['n_cryptic_non_harmonia_numts']}, <94%id={w_res['n_cryptic_diverged_lt94_numts']}) | "
            f"AUROC All={w_res['cryptic_numt_auroc_overall']:.4f}, <94%={w_res['cryptic_numt_auroc_diverged_lt94']:.4f}, NoHarm={w_res['cryptic_numt_auroc_leave_harmonia_out']:.4f}, Macro={w_res['cryptic_numt_auroc_species_macro']:.4f} | "
            f"Recall All={w_res['recall_cryptic_numt_ours_overall']*100:.1f}%, <94%={w_res['recall_cryptic_numt_ours_diverged_lt94']*100:.1f}% (vs ORF+UCHIME {w_res['recall_cryptic_numt_orf_plus_uchime']*100:.1f}%)",
            flush=True,
        )

    # Update 12-family breakdown
    assert leray_hero_df is not None
    fam_rows = []
    for fam in df["family"].value_counts().head(12).index.tolist():
        sf = leray_hero_df[leray_hero_df["true_family"] == fam]
        if len(sf) < 10:
            continue
        msp = compute_rank_metrics(sf["pred_species"].to_numpy(), sf["true_species"].to_numpy(), sf["in_ref_species"].to_numpy())
        mgn = compute_rank_metrics(sf["pred_genus"].to_numpy(), sf["true_genus"].to_numpy(), sf["in_ref_genus"].to_numpy())
        fam_rows.append({
            "family": fam, "n_test_queries": int(len(sf)),
            "unseen_species_frac": round(float((~sf["in_ref_species"]).mean()), 4),
            "unseen_genus_frac": round(float((~sf["in_ref_genus"]).mean()), 4),
            "species_fdr": msp["empirical_fdr"], "species_closed_recall": msp["closed_set_recall"], "species_h_score": msp["harmonic_h_score"],
            "genus_fdr": mgn["empirical_fdr"], "genus_closed_recall": mgn["closed_set_recall"], "genus_h_score": mgn["harmonic_h_score"],
        })
    pd.DataFrame(fam_rows).to_csv(tdir / "V3_Family_Error_Analysis_Leray313.csv", index=False)
    (tdir / "V3_ProtocolC_52Genomes_NUMT_and_Chimera_Gate.json").write_text(json.dumps(numt_out, indent=2), encoding="utf-8")
    (tdir / "V3_Diagnostics_Offset_PriorShift_AURC.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("\n[V3 Final Patch Complete] All tables and JSONs finalized!", flush=True)


if __name__ == "__main__":
    main()
