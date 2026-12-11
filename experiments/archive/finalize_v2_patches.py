"""Quick patch updating fair `SINTAX_CRC_5pct` (cutoff=0.0 raw top-1 parser) & Clipped Prior-Shift Tropical CRC."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.archive.run_complete_v2_evaluation import (  # noqa: E402
    blind_anchor_batch,
    compute_aurc,
    fit_calibrator_and_crc,
    singleton_safe_trimodal_features,
)
from experiments.lib.data.amplicon_slicer import translate_table5_safe  # noqa: E402
from experiments.lib.evaluation.conformal_hierarchy import (  # noqa: E402
    RANKS_COARSE_TO_FINE,
    assign_hierarchically,
    calibrate_fdr_threshold,
    compute_rank_metrics,
    paired_cluster_bootstrap_ci,
)
from experiments.lib.models.barcodebert_diagnostics import BarcodeBertEmbedder  # noqa: E402
from experiments.lib.models.lora_contrastive import embed_with_lora_model, load_amplicon_lora_checkpoint  # noqa: E402
from experiments.lib.models.vsearch_baselines import run_vsearch_sintax  # noqa: E402


def main() -> None:
    tdir = ROOT / "outputs/tables"
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")

    # 1. Fair Conformal-SINTAX (raw SINTAX probabilities 0.00..1.00 calibrated with CRC @ 5%)
    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_a = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    tst_a = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)
    ref_taxa_a = {r: set(ref_a[r]) for r in RANKS_COARSE_TO_FINE}
    cal_in_a = {r: cal_a[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}
    tst_in_a = {r: tst_a[r].isin(ref_taxa_a[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}

    res_a = pd.read_csv(tdir / "V2_ProtocolA_Complete_Results.csv")
    res_a = res_a[res_a["method"] != "SINTAX_CRC_5pct"].copy()
    preds_a = pd.read_parquet(ROOT / "outputs/runs/v2_protocolA_all_predictions.parquet")
    preds_a = preds_a[preds_a["method"] != "SINTAX_CRC_5pct"].copy()
    diag = json.loads((tdir / "V2_Diagnostics_BlindOffset_PriorShift_AURC.json").read_text())

    sx_rows, sx_preds = [], []
    for amp_col in ("folmer_658", "bf3_br2_418", "leray_313"):
        sx_cal = run_vsearch_sintax(ref_a, cal_a, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.0)
        sx_tst = run_vsearch_sintax(ref_a, tst_a, ref_seq_col="folmer_658", query_seq_col=amp_col, cutoff=0.0)
        sx_cal_p = {r: sx_cal[r].tolist() for r in RANKS_COARSE_TO_FINE}
        sx_tst_p = {r: sx_tst[r].tolist() for r in RANKS_COARSE_TO_FINE}
        sx_cal_sc = {r: sx_cal[f"{r}_conf"].to_numpy() for r in RANKS_COARSE_TO_FINE}
        sx_tst_sc = {r: sx_tst[f"{r}_conf"].to_numpy() for r in RANKS_COARSE_TO_FINE}
        sx_taus = {
            r: calibrate_fdr_threshold(
                sx_cal_sc[r], cal_in_a[r] & (sx_cal[r].to_numpy() == cal_a[r].to_numpy()), alpha=0.05
            ).tau
            for r in RANKS_COARSE_TO_FINE
        }
        sx_crc = assign_hierarchically(sx_tst_p, sx_tst_sc, sx_taus)
        if amp_col == "leray_313":
            for r in ("species", "genus"):
                s_aurc, s_pts = compute_aurc(sx_tst_sc[r], np.array(sx_tst_p[r]), tst_a[r].to_numpy(), tst_in_a[r])
                diag["aurc_curves"][f"SINTAX_{r}"] = {"aurc": s_aurc, "points": s_pts}

        sx_preds.append(
            pd.DataFrame(
                {
                    "accession": tst_a["accession"],
                    "split_global": tst_a["split_global"],
                    "amplicon": amp_col,
                    "method": "SINTAX_CRC_5pct",
                    "true_species": tst_a["species"],
                    "true_genus": tst_a["genus"],
                    "true_family": tst_a["family"],
                    "in_ref_species": tst_in_a["species"],
                    "in_ref_genus": tst_in_a["genus"],
                    "in_ref_family": tst_in_a["family"],
                    "pred_species": sx_crc["species"],
                    "pred_genus": sx_crc["genus"],
                    "pred_family": sx_crc["family"],
                }
            )
        )
        for r in ("species", "genus", "family"):
            m = compute_rank_metrics(sx_crc[r].to_numpy(), tst_a[r].to_numpy(), tst_in_a[r])
            sx_rows.append({"amplicon": amp_col, "method": "SINTAX_CRC_5pct", "rank": r, **m})
            fdr_v = m["empirical_fdr"]
            h_v = m["harmonic_h_score"]
            print(f"  [Fair SINTAX_CRC_5pct | {amp_col:11s} | {r:7s}] FDR={fdr_v:.4f} H={h_v:.4f}", flush=True)

    pd.concat([res_a, pd.DataFrame(sx_rows)], ignore_index=True).to_csv(
        tdir / "V2_ProtocolA_Complete_Results.csv", index=False
    )
    full_pa = pd.concat([preds_a, pd.concat(sx_preds, ignore_index=True)], ignore_index=True)
    full_pa.to_parquet(ROOT / "outputs/runs/v2_protocolA_all_predictions.parquet", index=False)

    boot_df = pd.read_csv(tdir / "V2_Bootstrap10k_CIs.csv")
    boot_df = boot_df[boot_df["baseline"] != "SINTAX_CRC_5pct"].copy()
    new_b = []
    h_fn = lambda p, t, ir: compute_rank_metrics(p, t, ir)["harmonic_h_score"]
    f_fn = lambda p, t, ir: compute_rank_metrics(p, t, ir)["empirical_fdr"]
    for amp in ("leray_313", "bf3_br2_418", "folmer_658"):
        sa = full_pa[full_pa["amplicon"] == amp]
        ours = sa[sa["method"] == "AmpliConformal_CRC_5pct"].reset_index(drop=True)
        base = sa[sa["method"] == "SINTAX_CRC_5pct"].reset_index(drop=True)
        cl = ours["true_species"].to_numpy()
        for r in ("species", "genus"):
            ch = paired_cluster_bootstrap_ci(
                cl, h_fn, base[f"pred_{r}"].to_numpy(), ours[f"pred_{r}"].to_numpy(),
                ours[f"true_{r}"].to_numpy(), ours[f"in_ref_{r}"].to_numpy(), n_boot=10_000,
            )
            cf = paired_cluster_bootstrap_ci(
                cl, f_fn, base[f"pred_{r}"].to_numpy(), ours[f"pred_{r}"].to_numpy(),
                ours[f"true_{r}"].to_numpy(), ours[f"in_ref_{r}"].to_numpy(), n_boot=10_000,
            )
            new_b.append(
                {
                    "amplicon": amp,
                    "rank": r,
                    "baseline": "SINTAX_CRC_5pct",
                    "proposed": "AmpliConformal_CRC_5pct",
                    "h_score_baseline": ch["method_a"],
                    "h_score_proposed": ch["method_b"],
                    "h_score_delta": ch["delta_b_minus_a"],
                    "h_score_ci95_low": ch["ci95_low"],
                    "h_score_ci95_high": ch["ci95_high"],
                    "fdr_baseline": cf["method_a"],
                    "fdr_proposed": cf["method_b"],
                    "fdr_delta": cf["delta_b_minus_a"],
                    "fdr_ci95_low": cf["ci95_low"],
                    "fdr_ci95_high": cf["ci95_high"],
                }
            )
            if amp == "leray_313":
                print(
                    f"  [Bootstrap 10k | Leray-313 | {r:7s}] vs Fair SINTAX_CRC_5pct: "
                    f"dH={ch['delta_b_minus_a']:+.4f} [{ch['ci95_low']:+.4f}, {ch['ci95_high']:+.4f}]",
                    flush=True,
                )
    pd.concat([boot_df, pd.DataFrame(new_b)], ignore_index=True).to_csv(tdir / "V2_Bootstrap10k_CIs.csv", index=False)

    # 2. Clipped Prior-Shift Tropical CRC update
    ref_b = df[df["split_biogeography"] == "ref_holarctic"].reset_index(drop=True)
    cal_b = df[df["split_biogeography"].str.startswith("calib_holarctic")].reset_index(drop=True)
    tst_b = df[df["split_biogeography"] == "test_tropical_shift"].reset_index(drop=True)
    base_emb = BarcodeBertEmbedder()
    lora_b = load_amplicon_lora_checkpoint(ROOT / "checkpoints/protocol_b_coord_lora/coord_lora.pt")
    ref_taxa_b = {r: set(ref_b[r]) for r in RANKS_COARSE_TO_FINE}
    cal_in_b = {r: cal_b[r].isin(ref_taxa_b[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}
    tst_in_b = {r: tst_b[r].isin(ref_taxa_b[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}
    ref_nt_b = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_b["folmer_658"]], dtype=np.uint8)
    ref_aa_b = np.array(
        [np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_b["folmer_658"]],
        dtype=np.uint8,
    )
    ref_vb_b = base_emb.embed(ref_b["folmer_658"].tolist(), batch_size=128)
    ref_vl_b = embed_with_lora_model(lora_b, ref_b["folmer_658"].tolist(), batch_size=128)

    trop_df = pd.read_csv(tdir / "V2_ProtocolB_TropicalShift_PriorAdjusted.csv")
    trop_df = trop_df[trop_df["method"] != "AmpliConformal_PriorShiftCRC_5pct"].copy()
    ps_rows = []
    for amp_col in ("folmer_658", "bf3_br2_418", "leray_313"):
        c_anc, c_qnt, c_qaa, _, _ = blind_anchor_batch(cal_b[amp_col].tolist())
        t_anc, t_qnt, t_qaa, _, _ = blind_anchor_batch(tst_b[amp_col].tolist())
        c_vb, t_vb = base_emb.embed(c_anc, batch_size=128), base_emb.embed(t_anc, batch_size=128)
        c_vl, t_vl = embed_with_lora_model(lora_b, c_anc, batch_size=128), embed_with_lora_model(lora_b, t_anc, batch_size=128)
        cp_b, cf_b = singleton_safe_trimodal_features(ref_b, ref_nt_b, ref_aa_b, ref_vb_b, ref_vl_b, c_qnt, c_qaa, c_vb, c_vl)
        tp_b, tf_b = singleton_safe_trimodal_features(ref_b, ref_nt_b, ref_aa_b, ref_vb_b, ref_vl_b, t_qnt, t_qaa, t_vb, t_vl)
        crc_shift, _, _, smeta = fit_calibrator_and_crc(cp_b, cf_b, tp_b, tf_b, cal_b, cal_in_b, alpha=0.05, use_prior_shift=True)
        diag["prior_shift"][amp_col] = smeta
        for r in ("species", "genus", "family"):
            m = compute_rank_metrics(crc_shift[r].to_numpy(), tst_b[r].to_numpy(), tst_in_b[r])
            ps_rows.append({"protocol": "Protocol_B_Tropical_Shift", "amplicon": amp_col, "method": "AmpliConformal_PriorShiftCRC_5pct", "rank": r, **m})
            print(
                f"  [Clipped PriorShift Tropical | {amp_col:11s} | {r:7s}] "
                f"FDR={m['empirical_fdr']:.4f} ClosedRec={m['closed_set_recall']:.4f} H={m['harmonic_h_score']:.4f}",
                flush=True,
            )
    pd.concat([trop_df, pd.DataFrame(ps_rows)], ignore_index=True).to_csv(
        tdir / "V2_ProtocolB_TropicalShift_PriorAdjusted.csv", index=False
    )
    (tdir / "V2_Diagnostics_BlindOffset_PriorShift_AURC.json").write_text(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
