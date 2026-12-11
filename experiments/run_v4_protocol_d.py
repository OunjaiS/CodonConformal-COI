"""Re-runs ONLY Protocol D (External Wet-Lab Short-Amplicon COI & PCR-Coamplified NUMT Validation)
on 100%-verified Latin binomial wet-lab records (`coleoptera_wetlab_external_validation_v4.parquet`),
preserving the completed V4 Protocol A, B, and C outputs untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from Bio.Seq import Seq
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_v3b_calibration_and_numt_cleanup import fit_codon_conformal_hybrid  # noqa: E402
from experiments.run_v3_benchmark import (  # noqa: E402
    AA_TO_IDX,
    RANKS_V3,
    assign_hierarchically_v3,
    calibrate_beta_ucb_fdr_threshold,
    extract_codon_and_foundation_features,
    fit_coleoptera_pssm,
    pssm_blind_anchor_batch,
    pssm_blind_anchor_single,
)
from experiments.run_v4_protocols_abc import _window_has_stop_or_frameshift  # noqa: E402
from experiments.lib.data.amplicon_slicer import TRIBOLIUM_FOLMER_219AA, _ALIGNER, translate_table5_safe  # noqa: E402
from experiments.lib.evaluation.conformal_hierarchy import compute_rank_metrics  # noqa: E402
from experiments.lib.models.barcodebert_diagnostics import BarcodeBertEmbedder  # noqa: E402
from experiments.lib.models.rdp_uchime_baselines import RDPNaiveBayes8mer, run_vsearch_uchime_ref  # noqa: E402
from experiments.lib.models.vsearch_baselines import run_vsearch_lca, run_vsearch_sintax  # noqa: E402


def _sw_oracle_offset(raw_seq: str) -> int:
    # Keep ambiguity codes: dropping them would shift the reading frame
    clean = "".join(c for c in raw_seq.upper() if c in "ACGTRYSWKMBDHVN")
    best = None
    for s_cand in (clean, str(Seq(clean).reverse_complement())):
        for frame in (0, 1, 2):
            prot, stops = translate_table5_safe(s_cand, frame=frame)
            if stops > 0 or len(prot) < 75:
                continue
            aln = _ALIGNER.align(TRIBOLIUM_FOLMER_219AA, prot)[0]
            tb, qb = aln.aligned
            if not len(tb):
                continue
            ts, qs = int(tb[0][0]), int(qb[0][0])
            off = (1 + 3 * ts) - (frame + 3 * qs)
            sc = float(aln.score)
            if best is None or sc > best[0]:
                best = (sc, off)
    return int(best[1]) if best is not None else -999


def main() -> None:
    tdir = ROOT / "outputs/tables"
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    wetlab_df = pd.read_parquet(ROOT / "data/processed/coleoptera_wetlab_external_validation_v4.parquet")

    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_a = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    pssm_a, gc1_a, gc2_a = fit_coleoptera_pssm(ref_a)
    ref_taxa_a = {r: set(ref_a[r]) for r in RANKS_V3}
    ref_nt_a = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)
    ref_aa_a = np.array([np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_a["folmer_658"]], dtype=np.uint8)

    wl_bio = wetlab_df[wetlab_df["record_type"] == "wetlab_short_amplicon"].reset_index(drop=True)
    wl_numt = wetlab_df[wetlab_df["record_type"].str.startswith("wetlab_pcr_numt")].reset_index(drop=True)
    wl_in_ref = {r: wl_bio[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_V3}

    print(
        f"=== Protocol D (Clean Verified Latin Binomials) ===\n"
        f"  N_short_amplicons={len(wl_bio)}, length={wl_bio['length_bp'].min()}-{wl_bio['length_bp'].max()} bp "
        f"(median {int(wl_bio['length_bp'].median())} bp), families={wl_bio['family'].nunique()}, "
        f"genera={wl_bio['genus'].nunique()}, species={wl_bio['species'].nunique()}\n"
        f"  In-ref species={(wl_in_ref['species']).sum()} ({(wl_in_ref['species']).mean()*100:.1f}%), "
        f"Unseen species={(~wl_in_ref['species']).mean()*100:.1f}% | "
        f"In-ref genus={(wl_in_ref['genus']).sum()} ({(wl_in_ref['genus']).mean()*100:.1f}%), "
        f"Unseen genus={(~wl_in_ref['genus']).mean()*100:.1f}%",
        flush=True,
    )

    # Multi-amplicon short calibration pool (313 bp + 418 bp from frozen `cal_a`, zero wet-lab labels!)
    cal_pool = pd.concat(
        [
            cal_a[["accession", "family", "genus", "species", "split_global"]].assign(sequence=cal_a["leray_313"].values),
            cal_a[["accession", "family", "genus", "species", "split_global"]].assign(sequence=cal_a["bf3_br2_418"].values),
        ],
        ignore_index=True,
    )
    cal_pool_in = {r: cal_pool[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_V3}

    # 1. Run all VSEARCH & UCHIME subprocesses BEFORE initializing PyTorch threads
    vs_wl = run_vsearch_lca(ref_a, wl_bio, ref_seq_col="folmer_658", query_seq_col="sequence", top_pct_margin=1.0, use_fixed_cutoffs=True)
    vs_wl_raw = run_vsearch_lca(ref_a, wl_bio, ref_seq_col="folmer_658", query_seq_col="sequence", top_pct_margin=1.0, use_fixed_cutoffs=False)
    vs_cal_raw = run_vsearch_lca(ref_a, cal_pool, ref_seq_col="folmer_658", query_seq_col="sequence", top_pct_margin=1.0, use_fixed_cutoffs=False)

    sx_wl = run_vsearch_sintax(ref_a, wl_bio, ref_seq_col="folmer_658", query_seq_col="sequence", cutoff=0.80)
    sx_wl_raw = run_vsearch_sintax(ref_a, wl_bio, ref_seq_col="folmer_658", query_seq_col="sequence", cutoff=0.0)
    sx_cal_raw = run_vsearch_sintax(ref_a, cal_pool, ref_seq_col="folmer_658", query_seq_col="sequence", cutoff=0.0)

    uch_wl_b = run_vsearch_uchime_ref(ref_a, wl_bio["sequence"].tolist())
    uch_wl_n = run_vsearch_uchime_ref(ref_a, wl_numt["sequence"].tolist())

    rdp_a = RDPNaiveBayes8mer().fit(ref_a, seq_col="folmer_658")
    rd_wl_raw = rdp_a.predict(wl_bio["sequence"].tolist(), n_boot=100, cutoff=None, seed=2026)
    rd_cal_raw = rdp_a.predict(cal_pool["sequence"].tolist(), n_boot=100, cutoff=None, seed=2026)
    rd_wl_80 = assign_hierarchically_v3(
        {r: rd_wl_raw[r].tolist() for r in RANKS_V3},
        {r: rd_wl_raw[f"{r}_conf"].to_numpy() for r in RANKS_V3},
        {"family": 0.80, "genus": 0.80, "species": 0.80},
    )

    vs_wl_crc = assign_hierarchically_v3(
        {r: vs_wl_raw[r].tolist() for r in RANKS_V3},
        {r: vs_wl_raw["top_pident"].to_numpy() / 100.0 for r in RANKS_V3},
        {
            r: calibrate_beta_ucb_fdr_threshold(
                vs_cal_raw["top_pident"].to_numpy() / 100.0,
                cal_pool_in[r] & (vs_cal_raw[r].to_numpy() == cal_pool[r].to_numpy()),
                alpha=0.05,
                conf_level=0.85,
            )
            for r in RANKS_V3
        },
    )
    sx_wl_crc = assign_hierarchically_v3(
        {r: sx_wl_raw[r].tolist() for r in RANKS_V3},
        {r: sx_wl_raw[f"{r}_conf"].to_numpy() for r in RANKS_V3},
        {
            r: calibrate_beta_ucb_fdr_threshold(
                sx_cal_raw[f"{r}_conf"].to_numpy(),
                cal_pool_in[r] & (sx_cal_raw[r].to_numpy() == cal_pool[r].to_numpy()),
                alpha=0.05,
                conf_level=0.85,
            )
            for r in RANKS_V3
        },
    )
    rd_wl_crc = assign_hierarchically_v3(
        {r: rd_wl_raw[r].tolist() for r in RANKS_V3},
        {r: rd_wl_raw[f"{r}_conf"].to_numpy() for r in RANKS_V3},
        {
            r: calibrate_beta_ucb_fdr_threshold(
                rd_cal_raw[f"{r}_conf"].to_numpy(),
                cal_pool_in[r] & (rd_cal_raw[r].to_numpy() == cal_pool[r].to_numpy()),
                alpha=0.05,
                conf_level=0.85,
            )
            for r in RANKS_V3
        },
    )

    # 2. Blind PSSM coordinate anchoring & exact concordance vs Smith-Waterman 219-aa protein alignment
    wl_anc_s, wl_qnt, wl_qaa, wl_offs, _ = pssm_blind_anchor_batch(wl_bio["sequence"].tolist(), pssm_a)
    sw_offs = np.array([_sw_oracle_offset(s) for s in wl_bio["sequence"]], dtype=np.int32)
    exact_0bp_wetlab = float((wl_offs == sw_offs).mean())
    within_3bp_wetlab = float((np.abs(wl_offs - sw_offs) <= 3).mean())
    print(f"  [Wet-Lab Blind PSSM Offset Recovery] Exact 0-bp={exact_0bp_wetlab*100:.2f}%, Within 3-bp={within_3bp_wetlab*100:.2f}%", flush=True)

    cal_anc_s, cal_qnt, cal_qaa, _, _ = pssm_blind_anchor_batch(cal_pool["sequence"].tolist(), pssm_a)

    # 3. Pretrained BarcodeBERT (Raw vs Zero-Shot PSSM-Anchored)
    torch.set_num_threads(8)
    bb_emb = BarcodeBertEmbedder(device="cpu")
    ref_vb = bb_emb.embed(ref_a["folmer_658"].tolist(), batch_size=256)
    wl_vb_raw = bb_emb.embed(wl_bio["sequence"].tolist(), batch_size=256)
    wl_vb_aln = bb_emb.embed(wl_anc_s, batch_size=256)
    cal_vb_aln = bb_emb.embed(cal_anc_s, batch_size=256)
    del bb_emb

    sim_raw = wl_vb_raw @ ref_vb.T
    sim_aln = wl_vb_aln @ ref_vb.T
    sim_cal_aln = cal_vb_aln @ ref_vb.T
    idx_raw = np.argmax(sim_raw, axis=1)
    idx_aln = np.argmax(sim_aln, axis=1)
    idx_cal_aln = np.argmax(sim_cal_aln, axis=1)
    bb_wl_raw = pd.DataFrame({r: ref_a[r].to_numpy()[idx_raw] for r in RANKS_V3})
    bb_wl_aln = pd.DataFrame({r: ref_a[r].to_numpy()[idx_aln] for r in RANKS_V3})
    bb_wl_aln_crc = assign_hierarchically_v3(
        {r: ref_a[r].to_numpy()[idx_aln].tolist() for r in RANKS_V3},
        {r: np.max(sim_aln, axis=1) for r in RANKS_V3},
        {
            r: calibrate_beta_ucb_fdr_threshold(
                np.max(sim_cal_aln, axis=1),
                cal_pool_in[r] & (ref_a[r].to_numpy()[idx_cal_aln] == cal_pool[r].to_numpy()),
                alpha=0.05,
                conf_level=0.85,
            )
            for r in RANKS_V3
        },
    )

    # 4. Frozen CodonConformal-COI (Standard Beta-UCB 5% and Unlabeled EM Prior-Shift 5%)
    cp_pool, cf_pool = extract_codon_and_foundation_features(ref_a, ref_nt_a, ref_aa_a, cal_qnt, cal_qaa, mode="3_CodonConformal_Full_GPUFree")
    tp_wl, tf_wl = extract_codon_and_foundation_features(ref_a, ref_nt_a, ref_aa_a, wl_qnt, wl_qaa, mode="3_CodonConformal_Full_GPUFree")

    crc_wl, _, _ = fit_codon_conformal_hybrid(
        cp_pool, cf_pool, tp_wl, tf_wl, cal_pool, cal_pool_in, cal_rdp=rd_cal_raw, tst_rdp=rd_wl_raw, alpha=0.05, conf_level=0.85, use_prior_shift=False
    )
    crc_wl_ps, _, wl_shift_meta = fit_codon_conformal_hybrid(
        cp_pool, cf_pool, tp_wl, tf_wl, cal_pool, cal_pool_in, cal_rdp=rd_cal_raw, tst_rdp=rd_wl_raw, alpha=0.05, use_prior_shift=True
    )

    t1_wl = {}
    for r in RANKS_V3:
        arr = np.array(tp_wl[r], dtype=object)
        if r in ("genus", "family"):
            sw = (tf_wl[r][:, 5] < 0.015) & (rd_wl_raw[f"{r}_conf"].to_numpy() >= 0.85)
            arr = np.where(sw, rd_wl_raw[r].to_numpy(), arr)
        t1_wl[r] = arr
    hero_t1_wl = pd.DataFrame(t1_wl)

    wetlab_tax_rows = []
    for mname, mdf in [
        ("BarcodeBERT_Vanilla_Top1", bb_wl_raw),
        ("BarcodeBERT_PSSM_Aligned_Top1", bb_wl_aln),
        ("CodonConformal_Top1_Blind", hero_t1_wl),
        ("VSEARCH_LCA", vs_wl),
        ("SINTAX_0.80", sx_wl),
        ("RDP_0.80", rd_wl_80),
        ("VSEARCH_CRC_5pct", vs_wl_crc),
        ("SINTAX_CRC_5pct", sx_wl_crc),
        ("RDP_CRC_5pct", rd_wl_crc),
        ("BarcodeBERT_PSSM_Aligned_CRC_5pct", bb_wl_aln_crc),
        ("CodonConformal_CRC_5pct", crc_wl),
        ("CodonConformal_PriorShiftCRC_5pct", crc_wl_ps),
    ]:
        for r in RANKS_V3:
            m = compute_rank_metrics(mdf[r].to_numpy(), wl_bio[r].to_numpy(), wl_in_ref[r])
            wetlab_tax_rows.append({"method": mname, "rank": r, **m})
            if r in ("species", "genus", "family"):
                print(f"  [Wet-Lab Tax | {mname:34s} | {r:7s}] FDR={m['empirical_fdr']:.4f} ClosedRec={m['closed_set_recall']:.4f} OCR={m['over_classification_rate']:.4f} H={m['harmonic_h_score']:.4f}", flush=True)

    # 5. Frozen Stage-1 Gate on Wet-Lab PCR-Coamplified NUMTs (N=26) & Wet-Lab Short COI
    def score_biophys_only(raw_seq: str) -> tuple[bool, float]:
        orf_bad = _window_has_stop_or_frameshift(raw_seq)
        d = pssm_blind_anchor_single(raw_seq, pssm_a)
        span = d["span_aa"]
        if orf_bad or d["stops"] > 0 or d["has_gap"] or span < 60:
            return True, 50.0
        ts = d["ts"]
        aa_sub = d["anchored_aa"][ts : ts + span]
        nt_pos = 1 + 3 * ts
        nt_sub = d["anchored_nt"][nt_pos : nt_pos + 3 * span]
        if len(nt_sub) < 3 * span:
            return True, 50.0
        nll = sum(-pssm_a[ts + k, AA_TO_IDX.get(a, AA_TO_IDX["X"])] for k, a in enumerate(aa_sub)) / span
        obs_gc1 = sum(c in "GC" for c in nt_sub[0::3]) / span
        obs_gc2 = sum(c in "GC" for c in nt_sub[1::3]) / span
        gc12_dev = abs(obs_gc1 - float(gc1_a[ts : ts + span].mean())) + abs(obs_gc2 - float(gc2_a[ts : ts + span].mean()))
        return False, float(nll + 3.0 * gc12_dev)

    cal_bio_pool = cal_pool[cal_pool["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])]
    tau_numt_short = float(np.quantile([score_biophys_only(s)[1] for s in cal_bio_pool["sequence"]], 0.962))

    wl_b_tups = [score_biophys_only(s) for s in wl_bio["sequence"]]
    wl_n_tups = [score_biophys_only(s) for s in wl_numt["sequence"]]
    wlb_orf = np.array([x[0] for x in wl_b_tups], dtype=bool)
    wlb_sc = np.array([x[1] for x in wl_b_tups], dtype=np.float64)
    wln_orf = np.array([x[0] for x in wl_n_tups], dtype=bool)
    wln_sc = np.array([x[1] for x in wl_n_tups], dtype=np.float64)

    wl_is_cryp = ~wln_orf
    wl_is_obv = wln_orf
    wlb_flag = wlb_orf | uch_wl_b["uchime_flag"].to_numpy() | (wlb_sc > tau_numt_short)
    wln_flag = wln_orf | uch_wl_n["uchime_flag"].to_numpy() | (wln_sc > tau_numt_short)
    wln_std = wln_orf | uch_wl_n["uchime_flag"].to_numpy()

    wl_cryp_auc = float(roc_auc_score(np.concatenate([np.zeros(len(wlb_sc)), np.ones(int(wl_is_cryp.sum()))]), np.concatenate([wlb_sc, wln_sc[wl_is_cryp]])))
    wetlab_summary = {
        "n_wetlab_short_amplicons": int(len(wl_bio)),
        "length_min_bp": int(wl_bio["length_bp"].min()),
        "length_median_bp": int(wl_bio["length_bp"].median()),
        "length_max_bp": int(wl_bio["length_bp"].max()),
        "n_lt350_leray_like": int((wl_bio["length_bp"] < 350).sum()),
        "n_ge350_bf3_like": int((wl_bio["length_bp"] >= 350).sum()),
        "n_species": int(wl_bio["species"].nunique()),
        "n_genera": int(wl_bio["genus"].nunique()),
        "n_families": int(wl_bio["family"].nunique()),
        "in_ref_species_count": int(wl_in_ref["species"].sum()),
        "in_ref_genus_count": int(wl_in_ref["genus"].sum()),
        "unseen_species_fraction": round(float((~wl_in_ref["species"]).mean()), 4),
        "unseen_genus_fraction": round(float((~wl_in_ref["genus"]).mean()), 4),
        "blind_pssm_exact_0bp_concordance": round(exact_0bp_wetlab, 4),
        "blind_pssm_within_3bp_concordance": round(within_3bp_wetlab, 4),
        "prior_shift_meta": wl_shift_meta,
        "n_wetlab_pcr_numts_total": int(len(wl_numt)),
        "n_wetlab_pcr_numts_obvious": int(wl_is_obv.sum()),
        "n_wetlab_pcr_numts_cryptic_inframe": int(wl_is_cryp.sum()),
        "wetlab_pcr_numt_total_recall_orf_plus_uchime": round(float(wln_std.mean()), 4),
        "wetlab_pcr_numt_total_recall_ours": round(float(wln_flag.mean()), 4),
        "wetlab_pcr_cryptic_numt_recall_orf_plus_uchime": round(float(wln_std[wl_is_cryp].mean()), 4),
        "wetlab_pcr_cryptic_numt_recall_ours": round(float(wln_flag[wl_is_cryp].mean()), 4),
        "wetlab_pcr_cryptic_numt_auroc_ours": round(wl_cryp_auc, 4),
        "wetlab_short_coi_retention_ours": round(float((~wlb_flag).mean()), 6),
    }
    print("  [Wet-Lab Summary]", json.dumps(wetlab_summary, indent=2), flush=True)
    pd.DataFrame(wetlab_tax_rows).to_csv(tdir / "V4_ProtocolD_WetLab_Taxonomic_Validation.csv", index=False)
    (tdir / "V4_ProtocolD_WetLab_Summary.json").write_text(json.dumps(wetlab_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
