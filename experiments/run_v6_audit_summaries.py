"""V6 Precision & Reproducibility Patch (`CodonConformal-COI`).

Resolves Round-2 audit items N1, N2, N3(5), N4, N6, N10, R11:
  1. Dynamically computes Protocol B split counts (`3,146` excluded; `4,043` ref; `1,260` calib including the
     4 held-out minor Holarctic families; `2,723` tropical test) directly from `coleoptera_coi_benchmark_v1.parquet`.
  2. Summarizes full 5-seed independent re-split metrics for BOTH `CodonConformal-COI` and `Conformal-VSEARCH`
     (including Species rank where `Conformal-VSEARCH` abstains in 1/5 re-splits and assigns species in 4/5 re-splits,
     plus min/max empirical FDR and `n_ref` ranges).
  3. Aligns `Table S7` (`V5_Hyperparameter_Sensitivity.csv`) 100% with `Table 5`'s unified artefact gate
     (`Table-5 ORF + VSEARCH UCHIME-ref + COX1 PSSM/GC1-2`) across `q in {0.950, 0.962, 0.975, 0.990}` AND adds
     the EM prior-shift clip sweep `clip_max in {2.5, 3.5, 5.0}` on Protocol B `Leray-313`.
  4. Computes and persists `wetlab_short_coi_retention_orf_plus_uchime` (`339/343 = 0.9883`) directly in
     `V4_ProtocolD_WetLab_Summary.json` so prose, Table 6, and Fig 7B read it dynamically from JSON.
  5. Records exact `data/processed/*.parquet` filenames and SHA-256 checksums in `V5_Dataset_Manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_v3b_calibration_and_numt_cleanup import fit_codon_conformal_hybrid  # noqa: E402
from experiments.lib.evaluation.prior_shift_conformal import calibrate_prior_shift_fdr_threshold  # noqa: E402
from experiments.run_v3_benchmark import (  # noqa: E402
    AA_TO_IDX,
    RANKS_V3,
    assign_hierarchically_v3,
    extract_codon_and_foundation_features,
    fit_coleoptera_pssm,
    precompute_biophysical_sim_matrices,
    pssm_blind_anchor_batch,
    pssm_blind_anchor_single,
)
from experiments.run_v4_protocols_abc import _window_has_stop_or_frameshift  # noqa: E402
from experiments.lib.data.amplicon_slicer import translate_table5_safe  # noqa: E402
from experiments.lib.evaluation.conformal_hierarchy import compute_rank_metrics  # noqa: E402
from experiments.lib.models.rdp_uchime_baselines import RDPNaiveBayes8mer, run_vsearch_uchime_ref  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score_biophys_only(raw_seq: str, pssm: np.ndarray, gc1: np.ndarray, gc2: np.ndarray) -> tuple[bool, float]:
    orf_bad = _window_has_stop_or_frameshift(raw_seq)
    d = pssm_blind_anchor_single(raw_seq, pssm)
    span = d["span_aa"]
    if orf_bad or d["stops"] > 0 or d["has_gap"] or span < 60:
        return True, 50.0
    ts = d["ts"]
    aa_sub = d["anchored_aa"][ts : ts + span]
    nt_pos = 1 + 3 * ts
    nt_sub = d["anchored_nt"][nt_pos : nt_pos + 3 * span]
    if len(nt_sub) < 3 * span:
        return True, 50.0
    nll = sum(-pssm[ts + k, AA_TO_IDX.get(a, AA_TO_IDX["X"])] for k, a in enumerate(aa_sub)) / span
    obs_gc1 = sum(c in "GC" for c in nt_sub[0::3]) / span
    obs_gc2 = sum(c in "GC" for c in nt_sub[1::3]) / span
    gc12_dev = abs(obs_gc1 - float(gc1[ts : ts + span].mean())) + abs(obs_gc2 - float(gc2[ts : ts + span].mean()))
    return False, float(nll + 3.0 * gc12_dev)


def main() -> None:
    tdir = ROOT / "outputs/tables"
    pq_bench = ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet"
    pq_numts = ROOT / "data/processed/coleoptera_52genomes_clean_unique_numts_v3.parquet"
    pq_art = ROOT / "data/processed/coleoptera_test5_artefacts_v1.parquet"
    pq_wetlab = ROOT / "data/processed/coleoptera_wetlab_external_validation_v4.parquet"

    df = pd.read_parquet(pq_bench)
    clean_numts = pd.read_parquet(pq_numts)
    art_v1 = pd.read_parquet(pq_art)
    wetlab_df = pd.read_parquet(pq_wetlab)

    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_a = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    tst_a = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)
    pssm_a, gc1_a, gc2_a = fit_coleoptera_pssm(ref_a)
    ref_taxa_a = {r: set(ref_a[r]) for r in RANKS_V3}
    cal_in_a = {r: cal_a[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_V3}
    tst_in_a = {r: tst_a[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_V3}
    ref_nt_a = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)
    ref_aa_a = np.array([np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)

    # 1. Protocol D: Persist exact `wetlab_short_coi_retention_orf_plus_uchime` into `V4_ProtocolD_WetLab_Summary.json`
    print("=== [1/3] Computing & Persisting Protocol D ORF+UCHIME-ref Retention ===", flush=True)
    wl_bio = wetlab_df[wetlab_df["record_type"] == "wetlab_short_amplicon"].reset_index(drop=True)
    uch_wl_b = run_vsearch_uchime_ref(ref_a, wl_bio["sequence"].tolist())
    wlb_orf = np.array([score_biophys_only(s, pssm_a, gc1_a, gc2_a)[0] for s in wl_bio["sequence"]], dtype=bool)
    wlb_std = wlb_orf | uch_wl_b["uchime_flag"].to_numpy()
    ret_orf_uch_cnt = int((~wlb_std).sum())
    ret_orf_uch_rate = round(float((~wlb_std).mean()), 4)

    wl_sum = json.loads((tdir / "V4_ProtocolD_WetLab_Summary.json").read_text(encoding="utf-8"))
    wl_sum["wetlab_short_coi_retention_orf_plus_uchime"] = ret_orf_uch_rate
    wl_sum["wetlab_short_coi_retained_count_orf_plus_uchime"] = ret_orf_uch_cnt
    wl_sum["wetlab_short_coi_retained_count_ours"] = int(round(wl_sum["wetlab_short_coi_retention_ours"] * wl_sum["n_wetlab_short_amplicons"]))
    (tdir / "V4_ProtocolD_WetLab_Summary.json").write_text(json.dumps(wl_sum, indent=2), encoding="utf-8")
    print(f"  Protocol D ORF+UCHIME-ref retention: {ret_orf_uch_cnt}/{len(wl_bio)} ({ret_orf_uch_rate*100:.2f}%)", flush=True)

    # 2. Hyperparameter Sensitivity Audit (`Table S7`) aligned 100% with Table 5 unified gate + q=0.990 + EM clip {2.5, 3.5, 5.0}
    print("=== [2/3] Recomputing Hyperparameter Sensitivity Audit (Unified Gate + EM Clip) ===", flush=True)
    _, c_qnt_a, c_qaa_a, _, _ = pssm_blind_anchor_batch(cal_a["leray_313"].tolist(), pssm_a)
    _, t_qnt_a, t_qaa_a, _, _ = pssm_blind_anchor_batch(tst_a["leray_313"].tolist(), pssm_a)
    c_sims_a = precompute_biophysical_sim_matrices(ref_nt_a, ref_aa_a, c_qnt_a, c_qaa_a)
    t_sims_a = precompute_biophysical_sim_matrices(ref_nt_a, ref_aa_a, t_qnt_a, t_qaa_a)
    cp_a, cf_a = extract_codon_and_foundation_features(ref_a, ref_nt_a, ref_aa_a, c_qnt_a, c_qaa_a, mode="3_CodonConformal_Full_GPUFree", precomputed_sims=c_sims_a)
    tp_a, tf_a = extract_codon_and_foundation_features(ref_a, ref_nt_a, ref_aa_a, t_qnt_a, t_qaa_a, mode="3_CodonConformal_Full_GPUFree", precomputed_sims=t_sims_a)
    rdp_a = RDPNaiveBayes8mer().fit(ref_a, seq_col="folmer_658")
    rc_a = rdp_a.predict(cal_a["leray_313"].tolist(), n_boot=100, cutoff=None, seed=2026)
    rt_a = rdp_a.predict(tst_a["leray_313"].tolist(), n_boot=100, cutoff=None, seed=2026)

    sens_rows = []
    for cl in (0.80, 0.85, 0.90, 0.95):
        crc_cl, _, _ = fit_codon_conformal_hybrid(cp_a, cf_a, tp_a, tf_a, cal_a, cal_in_a, cal_rdp=rc_a, tst_rdp=rt_a, alpha=0.05, conf_level=cl)
        for r in ("species", "genus"):
            m = compute_rank_metrics(crc_cl[r].to_numpy(), tst_a[r].to_numpy(), tst_in_a[r])
            sens_rows.append({
                "parameter": "conf_level_1_minus_delta", "value": cl, "protocol": "Protocol_A_Leray313",
                "rank_or_target": r, "fdr_or_retention": m["empirical_fdr"], "recall": m["closed_set_recall"], "h_score": m["harmonic_h_score"],
            })

    # Exact Table 5 Unified Artefact Gate sensitivity on Leray-313 (`Table-5 ORF + VSEARCH UCHIME-ref + COX1 PSSM/GC1-2`)
    cal_bio = cal_a[cal_a["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])].reset_index(drop=True)
    tst_bio = tst_a[tst_a["split_global"].isin(["test_unseen_species", "test_unseen_genus"])].reset_index(drop=True)
    numt_313 = [s[-313:] if len(s) >= 313 else s for s in clean_numts["sequence"]]
    numt_313 = [s for s in numt_313 if len(s) >= 250]

    c_tups = [score_biophys_only(s, pssm_a, gc1_a, gc2_a) for s in cal_bio["leray_313"]]
    c_sc = [x[1] for x in c_tups]
    b_tups = [score_biophys_only(s, pssm_a, gc1_a, gc2_a) for s in tst_bio["leray_313"]]
    n_tups = [score_biophys_only(s, pssm_a, gc1_a, gc2_a) for s in numt_313]
    uch_b = run_vsearch_uchime_ref(ref_a, tst_bio["leray_313"].tolist())
    uch_n = run_vsearch_uchime_ref(ref_a, numt_313)

    b_orf, b_nsc = np.array([x[0] for x in b_tups], dtype=bool), np.array([x[1] for x in b_tups], dtype=np.float64)
    n_orf, n_nsc = np.array([x[0] for x in n_tups], dtype=bool), np.array([x[1] for x in n_tups], dtype=np.float64)
    is_cryp = ~n_orf

    for q_val in (0.950, 0.962, 0.975, 0.990):
        tau_q = float(np.quantile(c_sc, q_val))
        b_flag = b_orf | uch_b["uchime_flag"].to_numpy() | (b_nsc > tau_q)
        n_flag = n_orf | uch_n["uchime_flag"].to_numpy() | (n_nsc > tau_q)
        cryp_rec = float(n_flag[is_cryp].mean())
        bio_ret = float((~b_flag).mean())
        sens_rows.append({
            "parameter": "tau_numt_quantile_unified_gate", "value": q_val, "protocol": "Protocol_C_Leray313_UnifiedGate",
            "rank_or_target": "cryptic_numt_vs_mt_retention", "fdr_or_retention": round(bio_ret, 4),
            "recall": round(cryp_rec, 4), "h_score": round(2 * bio_ret * cryp_rec / max(1e-6, bio_ret + cryp_rec), 4),
        })
        print(f"  [Unified Gate q={q_val:.3f}] CrypticRecall={cryp_rec*100:.1f}%, UnseenMtRetained={bio_ret*100:.1f}%", flush=True)

    # Programmatic Protocol B splits & EM clip sweep {2.5, 3.5, 5.0} on Leray-313
    n_excl_b = int((df["split_biogeography"] == "excluded_unannotated").sum())
    hol_pool = df[df["split_biogeography"].isin(["ref_holarctic", "calib_holarctic_closed", "calib_holarctic_unseen_species", "calib_holarctic_unseen_genus"])].copy()
    tst_b = df[df["split_biogeography"] == "test_tropical_shift"].reset_index(drop=True)
    fam_counts_hol = hol_pool[hol_pool["split_biogeography"] == "ref_holarctic"]["family"].value_counts()
    minor_cal_fams = sorted(fam_counts_hol[(fam_counts_hol >= 2) & (fam_counts_hol <= 14)].tail(10).index.tolist())
    hol_pool.loc[hol_pool["family"].isin(minor_cal_fams), "split_biogeography"] = "calib_holarctic_unseen_family"
    ref_b = hol_pool[hol_pool["split_biogeography"] == "ref_holarctic"].reset_index(drop=True)
    cal_b = hol_pool[hol_pool["split_biogeography"].str.startswith("calib_holarctic")].reset_index(drop=True)
    n_unseen_fam_seqs = int((~cal_b["family"].isin(set(ref_b["family"]))).sum())
    assert len(ref_b) + len(cal_b) + len(tst_b) + n_excl_b == len(df), "Protocol B partition sum mismatch!"

    pssm_b, _, _ = fit_coleoptera_pssm(ref_b)
    rdp_b = RDPNaiveBayes8mer().fit(ref_b, seq_col="folmer_658")
    ref_taxa_b = {r: set(ref_b[r]) for r in RANKS_V3}
    cal_in_b = {r: cal_b[r].isin(ref_taxa_b[r]).to_numpy() for r in RANKS_V3}
    tst_in_b = {r: tst_b[r].isin(ref_taxa_b[r]).to_numpy() for r in RANKS_V3}
    ref_nt_b = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_b["folmer_658"]], dtype=np.uint8)
    ref_aa_b = np.array([np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_b["folmer_658"]], dtype=np.uint8)
    _, c_qnt_b, c_qaa_b, _, _ = pssm_blind_anchor_batch(cal_b["leray_313"].tolist(), pssm_b)
    _, t_qnt_b, t_qaa_b, _, _ = pssm_blind_anchor_batch(tst_b["leray_313"].tolist(), pssm_b)
    cp_b, cf_b = extract_codon_and_foundation_features(ref_b, ref_nt_b, ref_aa_b, c_qnt_b, c_qaa_b, mode="3_CodonConformal_Full_GPUFree")
    tp_b, tf_b = extract_codon_and_foundation_features(ref_b, ref_nt_b, ref_aa_b, t_qnt_b, t_qaa_b, mode="3_CodonConformal_Full_GPUFree")
    rc_b = rdp_b.predict(cal_b["leray_313"].tolist(), n_boot=100, cutoff=None, seed=2026)
    rt_b = rdp_b.predict(tst_b["leray_313"].tolist(), n_boot=100, cutoff=None, seed=2026)

    # Fit StandardScaler + LogisticRegression identically to fit_codon_conformal_hybrid, then sweep max_odds_mult in {2.5, 3.5, 5.0}
    c_probs_b, t_probs_b, t_pred_b, c_corr_b = {}, {}, {}, {}
    for r in RANKS_V3:
        cp_arr = np.array(cp_b[r], dtype=object)
        tp_arr = np.array(tp_b[r], dtype=object)
        cb = rc_b[f"{r}_conf"].to_numpy()[:, None]
        tb = rt_b[f"{r}_conf"].to_numpy()[:, None]
        ca = (cp_arr == rc_b[r].to_numpy()).astype(np.float64)[:, None]
        ta = (tp_arr == rt_b[r].to_numpy()).astype(np.float64)[:, None]
        fc_mat = np.hstack([cf_b[r], cb, ca])
        ft_mat = np.hstack([tf_b[r], tb, ta])
        if r in ("genus", "family"):
            c_sw = (cf_b[r][:, 5] < 0.015) & (rc_b[f"{r}_conf"].to_numpy() >= 0.85)
            t_sw = (tf_b[r][:, 5] < 0.015) & (rt_b[f"{r}_conf"].to_numpy() >= 0.85)
            cp_arr = np.where(c_sw, rc_b[r].to_numpy(), cp_arr)
            tp_arr = np.where(t_sw, rt_b[r].to_numpy(), tp_arr)
        yc = cal_in_b[r] & (cp_arr == cal_b[r].to_numpy())
        sc = StandardScaler()
        Xc = sc.fit_transform(fc_mat)
        Xt = sc.transform(ft_mat)
        clf = LogisticRegression(C=1.0, max_iter=400, random_state=2026).fit(Xc, yc.astype(int))
        c_probs_b[r] = clf.predict_proba(Xc)[:, 1]
        t_probs_b[r] = clf.predict_proba(Xt)[:, 1]
        t_pred_b[r] = tp_arr.tolist()
        c_corr_b[r] = yc

    for clip_max in (2.5, 3.5, 5.0):
        taus_clip = {
            r: calibrate_prior_shift_fdr_threshold(
                c_probs_b[r], cal_in_b[r], c_corr_b[r], t_probs_b[r], alpha=0.05, max_odds_mult=clip_max
            ).tau
            for r in RANKS_V3
        }
        crc_clip = assign_hierarchically_v3(t_pred_b, t_probs_b, taus_clip)
        m_gn_b = compute_rank_metrics(crc_clip["genus"].to_numpy(), tst_b["genus"].to_numpy(), tst_in_b["genus"])
        sens_rows.append({
            "parameter": "em_odds_ratio_clip_max", "value": clip_max, "protocol": "Protocol_B_Tropical_Leray313",
            "rank_or_target": "genus", "fdr_or_retention": m_gn_b["empirical_fdr"],
            "recall": m_gn_b["closed_set_recall"], "h_score": m_gn_b["harmonic_h_score"],
        })
        print(f"  [EM clip_max={clip_max:.1f} | Tropical Leray-313 Genus] FDR={m_gn_b['empirical_fdr']*100:.2f}%, H={m_gn_b['harmonic_h_score']*100:.1f}%", flush=True)

    pd.DataFrame(sens_rows).to_csv(tdir / "V5_Hyperparameter_Sensitivity.csv", index=False)

    # 3. Update Manifest with programmatic Protocol B counts, exact Parquet paths, and complete 5-seed re-split summary
    print("=== [3/3] Updating Dataset Manifest with Exact Programmatic Counts & Paths ===", flush=True)
    seed_path = tdir / "V6_FiveSeed_ReSplit_Audit.csv"
    if not seed_path.exists():
        seed_path = tdir / "V5_Untouched_5Seed_Holdout_Audit.csv"
    seed_df = pd.read_csv(seed_path)
    m_old = json.loads((tdir / "milestone2_dataset_manifest.json").read_text(encoding="utf-8"))

    ours_m = ["CodonConformal_CRC_5pct", "CodonConformal_COI_5pct_target"]
    vs_m = ["VSEARCH_CRC_5pct", "Conformal_VSEARCH_5pct_target"]
    ours_gn = seed_df[seed_df["method"].isin(ours_m) & (seed_df["rank"] == "genus")]
    vs_gn = seed_df[seed_df["method"].isin(vs_m) & (seed_df["rank"] == "genus")]
    ours_sp = seed_df[seed_df["method"].isin(ours_m) & (seed_df["rank"] == "species")]
    vs_sp = seed_df[seed_df["method"].isin(vs_m) & (seed_df["rank"] == "species")]

    n_chim_art = int((art_v1["artefact_type"] == "pcr_chimera").sum())
    n_refseq_numt_art = int((art_v1["artefact_type"] != "pcr_chimera").sum())

    v6_manifest = {
        **m_old,
        "parquet_files": {
            "benchmark": {
                "path": "data/processed/coleoptera_coi_benchmark_v1.parquet",
                "n_rows": int(len(df)),
                "sha256": sha256_file(pq_bench),
            },
            "nuclear_numts_52genomes": {
                "path": "data/processed/coleoptera_52genomes_clean_unique_numts_v3.parquet",
                "n_rows": int(len(clean_numts)),
                "sha256": sha256_file(pq_numts),
            },
            "pcr_chimeras_and_v1_artefacts": {
                "path": "data/processed/coleoptera_test5_artefacts_v1.parquet",
                "n_rows": int(len(art_v1)),
                "n_pcr_chimeras_used_in_protocol_C": n_chim_art,
                "n_legacy_v1_refseq_numts": n_refseq_numt_art,
                "sha256": sha256_file(pq_art),
            },
            "wetlab_protocol_D": {
                "path": "data/processed/coleoptera_wetlab_external_validation_v4.parquet",
                "n_rows": int(len(wetlab_df)),
                "sha256": sha256_file(pq_wetlab),
            },
        },
        "sha256_benchmark_parquet_full": sha256_file(pq_bench),
        "sha256_52genomes_numts_parquet_full": sha256_file(pq_numts),
        "sha256_artefacts_parquet": sha256_file(pq_art),
        "sha256_wetlab_protocolD_parquet_full": sha256_file(pq_wetlab),
        "protocol_B_v4_final_splits": {
            "total_benchmark_haplotypes": int(len(df)),
            "excluded_lacking_country_or_coordinates": n_excl_b,
            "included_biogeography_annotated_total": int(len(ref_b) + len(cal_b) + len(tst_b)),
            "ref_holarctic": int(len(ref_b)),
            "calib_holarctic_total": int(len(cal_b)),
            "calib_holarctic_unseen_family_sequences": n_unseen_fam_seqs,
            "calib_holarctic_unseen_families_held_out": int(len(minor_cal_fams)),
            "calib_holarctic_unseen_family_names": minor_cal_fams,
            "test_tropical_shift": int(len(tst_b)),
        },
        "five_seed_resplit_summary": {
            "seeds": [101, 102, 103, 104, 105],
            "n_ref_min": int(ours_gn["n_ref"].min()),
            "n_ref_max": int(ours_gn["n_ref"].max()),
            "n_calib_min": int(ours_gn["n_calib"].min()),
            "n_calib_max": int(ours_gn["n_calib"].max()),
            "n_test_min": int(ours_gn["n_test"].min()),
            "n_test_max": int(ours_gn["n_test"].max()),
            "leray313_genus_h_ours_mean": round(float(ours_gn["harmonic_h_score"].mean()), 4),
            "leray313_genus_h_ours_sd": round(float(ours_gn["harmonic_h_score"].std(ddof=1)), 4),
            "leray313_genus_fdr_ours_mean": round(float(ours_gn["empirical_fdr"].mean()), 4),
            "leray313_genus_fdr_ours_min": round(float(ours_gn["empirical_fdr"].min()), 4),
            "leray313_genus_fdr_ours_max": round(float(ours_gn["empirical_fdr"].max()), 4),
            "leray313_genus_h_vsearch_crc_mean": round(float(vs_gn["harmonic_h_score"].mean()), 4),
            "leray313_genus_h_vsearch_crc_sd": round(float(vs_gn["harmonic_h_score"].std(ddof=1)), 4),
            "leray313_genus_fdr_vsearch_crc_mean": round(float(vs_gn["empirical_fdr"].mean()), 4),
            "leray313_species_h_ours_mean": round(float(ours_sp["harmonic_h_score"].mean()), 4),
            "leray313_species_h_ours_sd": round(float(ours_sp["harmonic_h_score"].std(ddof=1)), 4),
            "leray313_species_fdr_ours_mean": round(float(ours_sp["empirical_fdr"].mean()), 4),
            "leray313_species_fdr_ours_min": round(float(ours_sp["empirical_fdr"].min()), 4),
            "leray313_species_fdr_ours_max": round(float(ours_sp["empirical_fdr"].max()), 4),
            "leray313_species_h_vsearch_crc_mean": round(float(vs_sp["harmonic_h_score"].mean()), 4),
            "leray313_species_h_vsearch_crc_sd": round(float(vs_sp["harmonic_h_score"].std(ddof=1)), 4),
            "leray313_species_fdr_vsearch_crc_min": round(float(vs_sp["empirical_fdr"].min()), 4),
            "leray313_species_fdr_vsearch_crc_max": round(float(vs_sp["empirical_fdr"].max()), 4),
            "leray313_species_vsearch_crc_nonzero_seeds": int((vs_sp["harmonic_h_score"] > 0).sum()),
        },
    }
    # Keep alias for backward compatibility
    v6_manifest["untouched_5seed_summary"] = v6_manifest["five_seed_resplit_summary"]
    (tdir / "V5_Dataset_Manifest.json").write_text(json.dumps(v6_manifest, indent=2), encoding="utf-8")
    print("  [Programmatic Protocol B Splits]", json.dumps(v6_manifest["protocol_B_v4_final_splits"], indent=2), flush=True)
    print("  [5-Seed Re-Split Summary]", json.dumps(v6_manifest["five_seed_resplit_summary"], indent=2), flush=True)
    print("\n=== V6 PRECISION PATCH COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
