"""Table 3 follow-up: paired species-cluster bootstrap CIs for the AURC difference A4 vs. A5 / A6.

Table 3 reports Leray-313 Genus AURC 0.1328 for A4 (CodonConformal-COI) against 0.1385 (A5, + frozen
BarcodeBERT) and 0.1365 (A6, + Coord-LoRA BarcodeBERT) without a test. This audit recomputes the three
configurations exactly as published (A4: fit_codon_conformal_hybrid as in run_v4_protocols_abc.py; A5/A6:
the V3 ablation path of run_v3_benchmark.py), asserts that the published AURC values are reproduced, and
resamples test species clusters 10,000 times (seed 2026) to give 95% CIs for AURC(A4) - AURC(A5/A6).
Output: outputs/tables/V13_AURC_Paired_Bootstrap.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.lib.data.amplicon_slicer import translate_table5_safe  # noqa: E402
from experiments.lib.models.barcodebert_diagnostics import BarcodeBertEmbedder  # noqa: E402
from experiments.lib.models.lora_contrastive import embed_with_lora_model, load_amplicon_lora_checkpoint  # noqa: E402
from experiments.lib.models.rdp_uchime_baselines import RDPNaiveBayes8mer  # noqa: E402
from experiments.run_v3_benchmark import (  # noqa: E402
    RANKS_V3,
    compute_aurc,
    extract_codon_and_foundation_features,
    fit_coleoptera_pssm,
    fit_logistic_and_conformal_v3,
    precompute_biophysical_sim_matrices,
    pssm_blind_anchor_batch,
)
from experiments.run_v3b_calibration_and_numt_cleanup import fit_codon_conformal_hybrid  # noqa: E402

N_BOOT = 10_000
SEED = 2026
RANKS = ("genus", "species")


def aurc_only(scores, preds, truth, in_ref) -> float:
    return compute_aurc(scores, preds, truth, in_ref)[0]


def main() -> None:
    torch.set_num_threads(8)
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
    published = pd.read_csv(ROOT / "outputs/tables/V3_Table3_Ablation_and_Foundation_Comparison.csv")

    base_emb = BarcodeBertEmbedder(device="cpu")
    ref_vb = base_emb.embed(ref_a["folmer_658"].tolist(), batch_size=256)
    lora = load_amplicon_lora_checkpoint(ROOT / "checkpoints/protocol_a_coord_lora/coord_lora.pt", device=torch.device("cpu"))
    ref_vl = embed_with_lora_model(lora, ref_a["folmer_658"].tolist(), batch_size=256)

    clusters = tst_a["species"].to_numpy()
    uniq = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in uniq]
    rows = []
    for amp in ("leray_313", "bf3_br2_418"):
        cal_s, cq, ca, _, _ = pssm_blind_anchor_batch(cal_a[amp].tolist(), pssm_a)
        tst_s, tq, ta, _, _ = pssm_blind_anchor_batch(tst_a[amp].tolist(), pssm_a)
        cs = precompute_biophysical_sim_matrices(ref_nt, ref_aa, cq, ca)
        ts = precompute_biophysical_sim_matrices(ref_nt, ref_aa, tq, ta)
        emb = {
            "cal_vb": base_emb.embed(cal_s, batch_size=256), "tst_vb": base_emb.embed(tst_s, batch_size=256),
            "cal_vl": embed_with_lora_model(lora, cal_s, batch_size=256), "tst_vl": embed_with_lora_model(lora, tst_s, batch_size=256),
        }

        # A4 (published hero): stage-3 features + congeneric 8-mer profile, hybrid calibrator.
        cp, cf = extract_codon_and_foundation_features(ref_a, ref_nt, ref_aa, cq, ca, mode="3_CodonConformal_Full_GPUFree", precomputed_sims=cs)
        tp, tf = extract_codon_and_foundation_features(ref_a, ref_nt, ref_aa, tq, ta, mode="3_CodonConformal_Full_GPUFree", precomputed_sims=ts)
        rdp_c = rdp.predict(cal_a[amp].tolist(), n_boot=100, cutoff=None, seed=2026)
        rdp_t = rdp.predict(tst_a[amp].tolist(), n_boot=100, cutoff=None, seed=2026)
        _, a4_probs, _ = fit_codon_conformal_hybrid(cp, cf, tp, tf, cal_a, cal_in, cal_rdp=rdp_c, tst_rdp=rdp_t, alpha=0.05, conf_level=0.85)
        a4_preds = {}
        for r in RANKS_V3:
            arr = np.array(tp[r], dtype=object)
            if r in ("genus", "family"):
                sw = (tf[r][:, 5] < 0.015) & (rdp_t[f"{r}_conf"].to_numpy() >= 0.85)
                arr = np.where(sw, rdp_t[r].to_numpy(), arr)
            a4_preds[r] = arr
        configs = {"A4": (a4_probs, a4_preds)}

        # A5 / A6: V3 ablation stages 4 and 5 (renamed 5 and 6 in Table 3).
        for name, mode in (("A5", "4_Plus_Frozen_BarcodeBERT"), ("A6", "5_Plus_CoordLoRA_BarcodeBERT")):
            cpn, cfn = extract_codon_and_foundation_features(
                ref_a, ref_nt, ref_aa, cq, ca, ref_vb=ref_vb, q_vb=emb["cal_vb"], ref_vl=ref_vl, q_vl=emb["cal_vl"], mode=mode, precomputed_sims=cs
            )
            tpn, tfn = extract_codon_and_foundation_features(
                ref_a, ref_nt, ref_aa, tq, ta, ref_vb=ref_vb, q_vb=emb["tst_vb"], ref_vl=ref_vl, q_vl=emb["tst_vl"], mode=mode, precomputed_sims=ts
            )
            _, _, probs, _ = fit_logistic_and_conformal_v3(cpn, cfn, tpn, tfn, cal_a, cal_in, alpha=0.05)
            configs[name] = (probs, {r: np.array(tpn[r]) for r in RANKS_V3})

        stage = {"A4": "4_CodonConformal_Full_GPUFree", "A5": "5_Plus_Frozen_BarcodeBERT", "A6": "6_Plus_CoordLoRA_BarcodeBERT"}
        for r in RANKS:
            truth, inr = tst_a[r].to_numpy(), tst_in[r]
            full = {k: aurc_only(p[r], q[r], truth, inr) for k, (p, q) in configs.items()}
            for k, v in full.items():
                pub = published[(published["amplicon"] == amp) & (published["ablation_stage"] == stage[k]) & (published["rank"] == r)]["aurc"].iloc[0]
                assert abs(v - pub) < 5e-4, (amp, r, k, v, pub)
            rng = np.random.default_rng(SEED)
            deltas = {"A5": np.empty(N_BOOT), "A6": np.empty(N_BOOT)}
            for b in range(N_BOOT):
                idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
                a4 = aurc_only(configs["A4"][0][r][idx], configs["A4"][1][r][idx], truth[idx], inr[idx])
                for k in deltas:
                    deltas[k][b] = a4 - aurc_only(configs[k][0][r][idx], configs[k][1][r][idx], truth[idx], inr[idx])
            for k, d in deltas.items():
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({
                    "amplicon": amp, "rank": r, "comparison": f"A4_minus_{k}",
                    "aurc_a4": round(full["A4"], 4), "aurc_other": round(full[k], 4),
                    "delta": round(full["A4"] - full[k], 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4),
                    "share_boot_a4_lower": round(float((d < 0).mean()), 4),
                })
                print(rows[-1], flush=True)

    out = ROOT / "outputs/tables/V13_AURC_Paired_Bootstrap.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
