"""V2 Publication-Grade Figure Suite (Figures 1-6) for *Molecular Ecology Resources*.

Generates vector PDFs + 300-DPI PNGs in `outputs/figures/` incorporating all 5 Reviewer-#2 upgrades:
  - Fig1_Biogeography_and_PhaseCollapse.{pdf,png}:
      (A) Biogeographic representation across top 10 Coleoptera families;
      (B) Blind coordinate anchoring & Tri-Modal recovery across 658 / 418 / 313 bp.
  - Fig2_RiskCoverage_and_MatchedFDR.{pdf,png}:
      (A) Full Risk-Coverage Pareto Curves (AURC) on Leray-313 comparing Conformal-VSEARCH,
          Conformal-SINTAX, and AmpliConformal-COI;
      (B) Matched-5%-Risk Open-Set H-Score across Species and Genus ranks.
  - Fig3_Bootstrap10k_and_Ablation.{pdf,png}:
      (A) 10,000x Cluster-Paired Bootstrap 95% CIs (including Conformal-VSEARCH & Conformal-SINTAX);
      (B) Step-by-Step Additive Ablation (`NT` -> `+AA` -> `+Frozen BarcodeBERT` -> `+Coord-LoRA`).
  - Fig4_Tropical_PriorShift_Conformal.{pdf,png}:
      (A) Holarctic -> Tropical Genus & Family FDR before vs. after Unlabeled Prior-Shift EM Adjustment;
      (B) Tropical Genus H-Score across 658 / 418 / 313 bp (N=2,723).
  - Fig5_Unsupervised_Biophysical_NUMT_Gate.{pdf,png}:
      (A) Blind Zero-Shot Cryptic In-Frame RefSeq NUMT Detection (0.0% ORF filter vs >81% Biophysical PSSM+GC12);
      (B) Obvious NUMTs, Cryptic NUMTs, PCR Chimeras, and Unseen Beetle Retention across lengths.
  - Fig6_Family_ErrorAnalysis_and_NoiseRobustness.{pdf,png}:
      (A) Taxonomic performance across the 12 major Coleoptera families on Leray-313;
      (B) Robustness under ±6 bp random primer-trimming jitter + 0.5% and 1.0% sequencing error.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

AMP_LABELS = {
    "folmer_658": "Folmer (658 bp)",
    "bf3_br2_418": "BF3/BR2 (418 bp)",
    "leray_313": "Leray (313 bp)",
}


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 300,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.pdf & .png")


def make_fig1(df_bench: pd.DataFrame, res_a: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    top_fams = df_bench["family"].value_counts().head(10).index.tolist()[::-1]
    hol = [int(((df_bench["family"] == f) & (df_bench["biogeographic_realm"] == "holarctic_temperate")).sum()) for f in top_fams]
    trop = [int(((df_bench["family"] == f) & (df_bench["biogeographic_realm"].str.startswith("tropical_"))).sum()) for f in top_fams]
    y = np.arange(len(top_fams))
    h = 0.38
    ax1.barh(y + h / 2, hol, height=h, color="#0072B2", label="Holarctic / Temperate")
    ax1.barh(y - h / 2, trop, height=h, color="#D55E00", label="Tropical Megadiverse (62.3% unseen genera)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(top_fams)
    ax1.set_xlabel("Curated Unique COI Haplotypes")
    ax1.set_title("A. Biogeographic Disparity Across Major Families")
    ax1.legend(loc="lower right", fontsize=8.3)

    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    sp = res_a[res_a["rank"] == "species"]
    series = [
        ("BarcodeBERT_Vanilla_Top1", "BarcodeBERT (Vanilla Raw)", "#CC79A7", "--", "o"),
        ("BarcodeBERT_Aligned_Top1", "BarcodeBERT (Zero-Shot Coord-Aligned)", "#009E73", "-.", "s"),
        ("AmpliConformal_Top1_Blind", "AmpliConformal-COI (100% Blind Offset, Ours)", "#D55E00", "-", "^"),
        ("VSEARCH_LCA", "VSEARCH + LCA (97%)", "#56B4E9", ":", "d"),
    ]
    x = np.arange(len(amps))
    for mkey, lbl, col, ls, mk in series:
        vals = [float(sp[(sp["amplicon"] == a) & (sp["method"] == mkey)]["closed_set_recall"].iloc[-1]) * 100.0 for a in amps]
        ax2.plot(x, vals, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=6.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax2.set_ylim(-3, 103)
    ax2.set_ylabel("Closed-Set Species Recall (%)")
    ax2.set_title("B. Short-Amplicon Phase Collapse & Blind Recovery")
    ax2.legend(loc="lower left", fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir, "Fig1_Biogeography_and_PhaseCollapse")


def make_fig2(res_a: pd.DataFrame, diag_json: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # Panel A: Genus Risk-Coverage Curves on Leray-313
    curves = diag_json["aurc_curves"]
    for key, lbl, col, ls in [
        ("AmpliConformal_genus", f"AmpliConformal-COI [Genus AURC={curves['AmpliConformal_genus']['aurc']:.3f}]", "#D55E00", "-"),
        ("VSEARCH_genus", f"Conformal-VSEARCH [Genus AURC={curves['VSEARCH_genus']['aurc']:.3f}]", "#56B4E9", "--"),
        ("SINTAX_genus", f"Conformal-SINTAX [Genus AURC={curves['SINTAX_genus']['aurc']:.3f}]", "#E69F00", "-."),
    ]:
        pts = curves[key]["points"]
        ax1.plot([p["coverage"] * 100 for p in pts], [p["fdr"] * 100 for p in pts], label=lbl, color=col, linestyle=ls, linewidth=2.2)
    ax1.axhline(5.0, color="#222222", linestyle=":", linewidth=1.1, label="Target Risk Bound (FDR = 5%)")
    ax1.set_xlabel("Assigned Query Coverage (%)")
    ax1.set_ylabel("Empirical False Discovery Rate (%)")
    ax1.set_ylim(-1, 35)
    ax1.set_title("A. Risk-Coverage Frontier on Leray-313 (Genus Rank)")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.grid(alpha=0.25)

    # Panel B: Matched 5%-CRC Comparison (VSEARCH_CRC_5pct vs SINTAX_CRC_5pct vs AmpliConformal_CRC_5pct on Leray-313 & Folmer-658)
    cats = ["Leray-313\nSpecies", "Leray-313\nGenus", "Folmer-658\nSpecies", "Folmer-658\nGenus"]
    pairs = [("leray_313", "species"), ("leray_313", "genus"), ("folmer_658", "species"), ("folmer_658", "genus")]
    xc = np.arange(len(cats))
    w = 0.24
    for j, (mkey, lbl, col) in enumerate([
        ("VSEARCH_CRC_5pct", "Conformal-Calibrated VSEARCH (5%)", "#56B4E9"),
        ("SINTAX_CRC_5pct", "Conformal-Calibrated SINTAX (5%)", "#E69F00"),
        ("AmpliConformal_CRC_5pct", "AmpliConformal-COI (CRC 5%, Ours)", "#D55E00"),
    ]):
        vals = [
            float(res_a[(res_a["amplicon"] == a) & (res_a["rank"] == r) & (res_a["method"] == mkey)]["harmonic_h_score"].iloc[-1]) * 100.0
            for a, r in pairs
        ]
        ax2.bar(xc + (j - 1) * w, vals, width=w, color=col, label=lbl)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Harmonic H-Score (%) at Matched 5% Conformal Risk")
    ax2.set_title("B. Fair Matched-Risk Comparison Against Calibrated Baselines")
    ax2.legend(loc="lower right", fontsize=8.0)
    fig.tight_layout()
    _save(fig, out_dir, "Fig2_OpenSet_RiskControl_ProtocolA")


def make_fig3(boot_df: pd.DataFrame, ab_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    sub = boot_df[(boot_df["amplicon"] == "leray_313") & (boot_df["baseline"].isin(["VSEARCH_CRC_5pct", "SINTAX_CRC_5pct", "VSEARCH_LCA", "SINTAX_0.80"]))].reset_index(drop=True)
    name_map = {
        "VSEARCH_CRC_5pct": "Conformal-VSEARCH (5%)",
        "SINTAX_CRC_5pct": "Conformal-SINTAX (5%)",
        "VSEARCH_LCA": "VSEARCH + LCA (97/90%)",
        "SINTAX_0.80": "SINTAX (0.80)",
    }
    lbls = [f"{name_map[r.baseline]} [{r.rank.capitalize()}]" for r in sub.itertuples()]
    y = np.arange(len(sub))
    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    for i, r in enumerate(sub.itertuples()):
        col = "#D55E00" if r.rank == "species" else "#0072B2"
        ax1.errorbar(
            r.h_score_delta * 100.0,
            i,
            xerr=[[max(0.0, (r.h_score_delta - r.h_score_ci95_low) * 100.0)], [max(0.0, (r.h_score_ci95_high - r.h_score_delta) * 100.0)]],
            fmt="o",
            color=col,
            capsize=3.5,
            linewidth=1.8,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.3)
    ax1.set_xlabel("Delta H-Score (Percentage Points, AmpliConformal - Baseline)")
    ax1.set_title("A. Leray-313 Paired Cluster Bootstrap 95% CIs (10,000x)")

    # Panel B: Additive Ablation on Leray-313
    stages = ["1_nt_only", "2_nt_plus_aa", "3_nt_aa_frozen_bert", "full_trimodal_lora"]
    st_lbls = ["NT Identity\nOnly", "+ Table-5\nAA Motif", "+ Frozen\nCoord-BERT", "+ Coord-LoRA\n(Full Ours)"]
    xa = np.arange(len(stages))
    sub_ab = ab_df[ab_df["amplicon"] == "leray_313"]
    sp_h = [float(sub_ab[(sub_ab["ablation_stage"] == s) & (sub_ab["rank"] == "species")]["crc5_harmonic_h_score"].iloc[0]) * 100 for s in stages]
    gn_h = [float(sub_ab[(sub_ab["ablation_stage"] == s) & (sub_ab["rank"] == "genus")]["crc5_harmonic_h_score"].iloc[0]) * 100 for s in stages]
    ax2.plot(xa, sp_h, marker="o", linewidth=2.2, color="#D55E00", label="Species H-Score (CRC 5%)")
    ax2.plot(xa, gn_h, marker="s", linewidth=2.2, color="#0072B2", label="Genus H-Score (CRC 5%)")
    ax2.set_xticks(xa)
    ax2.set_xticklabels(st_lbls, fontsize=8.5)
    ax2.set_ylabel("Harmonic H-Score (%) on Leray-313")
    ax2.set_title("B. Step-by-Step Additive Component Ablation")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir, "Fig3_Bootstrap10k_ForestPlot")


def make_fig4(trop_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    x = np.arange(len(amps))
    w = 0.20
    gen = trop_df[trop_df["rank"] == "genus"]

    for j, (mkey, lbl, col) in enumerate([
        ("VSEARCH_LCA", "VSEARCH + LCA (90% Genus)", "#56B4E9"),
        ("AmpliConformal_StandardCRC_5pct", "AmpliConformal (Unadjusted Holarctic CRC 5%)", "#E69F00"),
        ("AmpliConformal_PriorShiftCRC_5pct", "AmpliConformal (Prior-Shift EM CRC 5%, Ours)", "#009E73"),
    ]):
        fdrs = [float(gen[(gen["amplicon"] == a) & (gen["method"] == mkey)]["empirical_fdr"].iloc[-1]) * 100.0 for a in amps]
        ax1.bar(x + (j - 1) * w, fdrs, width=w, color=col, label=lbl)
    ax1.axhline(5.0, color="#222222", linestyle="--", linewidth=1.2, label="Target Risk Bound (FDR = 5%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax1.set_ylabel("Empirical Tropical Genus FDR (%)")
    ax1.set_title("A. Unlabeled Prior-Shift Correction Restores Genus Risk Control")
    ax1.legend(loc="upper left", fontsize=7.8)

    # Panel B: Family-level & Genus-level Tropical H-Score under Prior-Shift CRC vs Baselines (Leray-313)
    sub_l = trop_df[trop_df["amplicon"] == "leray_313"]
    m_list = [
        ("VSEARCH_LCA", "VSEARCH + LCA", "#56B4E9"),
        ("SINTAX_0.80", "SINTAX (0.80)", "#E69F00"),
        ("SINTAX_0.50", "SINTAX (0.50)", "#F0E442"),
        ("AmpliConformal_PriorShiftCRC_5pct", "AmpliConformal (Prior-Shift CRC 5%)", "#009E73"),
    ]
    xr = np.arange(2)
    for j, (mk, lbl, col) in enumerate(m_list):
        vals = [
            max(0.0, float(sub_l[(sub_l["method"] == mk) & (sub_l["rank"] == rk)]["harmonic_h_score"].iloc[-1])) * 100.0
            for rk in ("genus", "family")
        ]
        ax2.bar(xr + (j - 1.5) * 0.18, vals, width=0.18, color=col, label=lbl)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(["Tropical Genus Backoff\n(62.3% Unseen Genera)", "Tropical Family Backoff\n(Leray-313, N=2,723)"])
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("Harmonic H-Score (%)")
    ax2.set_title("B. Safe Hierarchical Assignment on Tropical Beetles")
    ax2.legend(loc="upper left", fontsize=8.0)
    fig.tight_layout()
    _save(fig, out_dir, "Fig4_Tropical_Biogeographic_Shift")


def make_fig5(numt_json: dict, out_dir: Path) -> None:
    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(amps))
    w = 0.24
    r_orf = [numt_json[a]["recall_cryptic_numt_orf_only"] * 100.0 for a in amps]
    r_emb = [numt_json[a]["recall_cryptic_numt_emb_only"] * 100.0 for a in amps]
    r_gate = [numt_json[a]["recall_cryptic_numt_gate"] * 100.0 for a in amps]

    ax1.bar(x - w, r_orf, width=w, color="#999999", label="Standard Table-5 ORF Stop-Codon Filter (0%)")
    ax1.bar(x, r_emb, width=w, color="#56B4E9", label="Embedding Novelty Distance Only")
    ax1.bar(x + w, r_gate, width=w, color="#D55E00", label="Unsupervised COX1 PSSM + GC1/2 Gate (Ours)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Cryptic In-Frame RefSeq NUMT Recall (%)")
    ax1.set_title("A. Zero-Shot Detection of Authentic Cryptic NUMTs (AUROC=0.92-0.93)")
    ax1.legend(loc="upper right", fontsize=7.8)

    cats = ["Obvious\nNUMTs", "Cryptic In-Frame\nNUMTs", "PCR\nChimeras", "True Unseen\nBeetles Retained"]
    xc = np.arange(len(cats))
    v658 = [
        numt_json["folmer_658"]["recall_obvious_numt_gate"] * 100.0,
        numt_json["folmer_658"]["recall_cryptic_numt_gate"] * 100.0,
        numt_json["folmer_658"]["recall_chimera_gate"] * 100.0,
        numt_json["folmer_658"]["true_unseen_beetle_pass_rate"] * 100.0,
    ]
    v313 = [
        numt_json["leray_313"]["recall_obvious_numt_gate"] * 100.0,
        numt_json["leray_313"]["recall_cryptic_numt_gate"] * 100.0,
        numt_json["leray_313"]["recall_chimera_gate"] * 100.0,
        numt_json["leray_313"]["true_unseen_beetle_pass_rate"] * 100.0,
    ]
    ax2.bar(xc - 0.18, v658, width=0.34, color="#0072B2", label="Folmer (658 bp)")
    ax2.bar(xc + 0.18, v313, width=0.34, color="#009E73", label="Leray (313 bp)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("B. Unified Tree-Free Artefact Filtering & Taxon Retention")
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    _save(fig, out_dir, "Fig5_Cryptic_NUMT_and_Chimera_Gate")


def make_fig6(fam_df: pd.DataFrame, noise_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    f_sorted = fam_df.sort_values("genus_h_score", ascending=True).reset_index(drop=True)
    y = np.arange(len(f_sorted))
    ax1.barh(y + 0.18, f_sorted["species_h_score"] * 100.0, height=0.34, color="#D55E00", label="Species H-Score (CRC 5%)")
    ax1.barh(y - 0.18, f_sorted["genus_h_score"] * 100.0, height=0.34, color="#0072B2", label="Genus H-Score (CRC 5%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r.family} (n={r.n_test_queries})" for r in f_sorted.itertuples()], fontsize=8.3)
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Harmonic H-Score (%) on Leray-313")
    ax1.set_title("A. Family-Level Performance Across 12 Major Families")
    ax1.legend(loc="lower right", fontsize=8.2)

    conds = ["Clean_Leray_313", "Jitter_6bp_Noise_0.5pct", "Jitter_6bp_Noise_1.0pct"]
    clbls = ["Clean\nLeray-313", "±6 bp Primer Jitter\n+ 0.5% Base Error", "±6 bp Primer Jitter\n+ 1.0% Base Error"]
    xn = np.arange(len(conds))
    sp_n = [float(noise_df[(noise_df["condition"] == c) & (noise_df["rank"] == "species")]["harmonic_h_score"].iloc[0]) * 100 for c in conds]
    gn_n = [float(noise_df[(noise_df["condition"] == c) & (noise_df["rank"] == "genus")]["harmonic_h_score"].iloc[0]) * 100 for c in conds]
    sp_fdr = [float(noise_df[(noise_df["condition"] == c) & (noise_df["rank"] == "species")]["empirical_fdr"].iloc[0]) * 100 for c in conds]

    ax2.bar(xn - 0.22, sp_n, width=0.22, color="#D55E00", label="Species H-Score (%)")
    ax2.bar(xn, gn_n, width=0.22, color="#0072B2", label="Genus H-Score (%)")
    ax2.bar(xn + 0.22, sp_fdr, width=0.22, color="#009E73", label="Empirical Species FDR (%)")
    ax2.axhline(5.0, color="#222222", linestyle="--", linewidth=1.1, label="5% Risk Bound")
    ax2.set_xticks(xn)
    ax2.set_xticklabels(clbls, fontsize=8.4)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("B. Blind Offset Robustness to Primer Jitter & Sequencing Noise")
    ax2.legend(loc="upper right", fontsize=7.8)
    fig.tight_layout()
    _save(fig, out_dir, "Fig6_Family_ErrorAnalysis_and_NoiseRobustness")


def main() -> None:
    _set_style()
    tdir = ROOT / "outputs/tables"
    out_dir = ROOT / "outputs/figures"
    df_bench = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    res_a = pd.read_csv(tdir / "V2_ProtocolA_Complete_Results.csv")
    ab_df = pd.read_csv(tdir / "V2_Table3_Additive_Ablation.csv")
    noise_df = pd.read_csv(tdir / "V2_Noise_and_PrimerJitter_StressTest.csv")
    boot_df = pd.read_csv(tdir / "V2_Bootstrap10k_CIs.csv")
    trop_df = pd.read_csv(tdir / "V2_ProtocolB_TropicalShift_PriorAdjusted.csv")
    fam_df = pd.read_csv(tdir / "V2_Family_Error_Analysis_Leray313.csv")
    numt_json = json.loads((tdir / "V2_ProtocolC_Unsupervised_Biophysical_NUMT_Gate.json").read_text())
    diag_json = json.loads((tdir / "V2_Diagnostics_BlindOffset_PriorShift_AURC.json").read_text())

    make_fig1(df_bench, res_a, out_dir)
    make_fig2(res_a, diag_json, out_dir)
    make_fig3(boot_df, ab_df, out_dir)
    make_fig4(trop_df, out_dir)
    make_fig5(numt_json, out_dir)
    make_fig6(fam_df, noise_df, out_dir)
    print("\n[V2 Figures 1-6 Complete] Saved vector PDFs & 300-DPI PNGs in outputs/figures/")


if __name__ == "__main__":
    main()
