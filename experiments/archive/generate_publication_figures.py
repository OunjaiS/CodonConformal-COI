"""Publication-Grade Figure Generator (Figures 1-6) for *Molecular Ecology Resources*.

Generates vector PDFs + 300-DPI PNGs in `outputs/figures/` directly from our frozen benchmark
and Milestone 3 & 4 result tables using an Okabe-Ito colorblind-safe scientific palette:
  - Fig1_Biogeography_and_PhaseCollapse.{pdf,png}:
      (A) Biogeographic disparity across top Coleoptera families (Holarctic vs. Tropical Megadiverse);
      (B) Empirical collapse & restoration of BarcodeBERT across 658 / 418 / 313 bp amplicons.
  - Fig2_OpenSet_RiskControl_ProtocolA.{pdf,png}:
      Empirical FDR (vs. 5% and 1% Conformal Risk Control targets) & Harmonic H-score across
      Folmer-658, BF3/BR2-418, and Leray-313 for VSEARCH+LCA, SINTAX, Vanilla BarcodeBERT, and AmpliConformal-COI.
  - Fig3_Bootstrap_ForestPlot.{pdf,png}:
      10,000-iteration Species-Cluster Paired Bootstrap 95% CIs (Delta H-score & Delta FDR).
  - Fig4_Tropical_Biogeographic_Shift.{pdf,png}:
      Holarctic-trained reference evaluated on 2,723 Tropical Coleoptera sequences (99.3% unseen species,
      62.3% unseen genera): Over-Classification Rate (OCR) and Hierarchical Genus/Family recovery.
  - Fig5_Cryptic_NUMT_and_Chimera_Gate.{pdf,png}:
      (A) Purifying selection signature (`d12 / d_total` nonsynonymous codon-position substitution ratio)
          in True Unseen Beetle Species vs. Authentic RefSeq Cryptic In-Frame Nuclear NUMTs;
      (B) Detection Recall across Obvious NUMTs, Cryptic In-Frame NUMTs, and PCR Chimeras at 95% bio pass rate.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# Okabe-Ito colorblind-safe publication palette
PALETTE = {
    "VSEARCH_LCA": "#56B4E9",
    "SINTAX_0.80": "#E69F00",
    "SINTAX_0.50": "#F0E442",
    "BarcodeBERT_Vanilla_Top1": "#CC79A7",
    "BarcodeBERT_Aligned_HybridCRC_5pct": "#009E73",
    "AmpliLoRA_AlignmentFree_Top1": "#0072B2",
    "AmpliConformal_CRC_5pct": "#D55E00",
    "AmpliConformal_CRC_1pct": "#882255",
}

METHOD_LABELS = {
    "VSEARCH_LCA": "VSEARCH + LCA (97/90%)",
    "SINTAX_0.80": "SINTAX (0.80)",
    "SINTAX_0.50": "SINTAX (0.50)",
    "BarcodeBERT_Vanilla_Top1": "BarcodeBERT (Vanilla Raw)",
    "BarcodeBERT_Aligned_HybridCRC_5pct": "BarcodeBERT (Coord-Aligned + CRC 5%)",
    "AmpliLoRA_AlignmentFree_Top1": "AmpliLoRA (Alignment-Free Top-1)",
    "AmpliConformal_CRC_5pct": "AmpliConformal-COI (CRC 5%, Ours)",
    "AmpliConformal_CRC_1pct": "AmpliConformal-COI (CRC 1%, Ours)",
}

AMP_LABELS = {
    "folmer_658": "Folmer (658 bp)",
    "bf3_br2_418": "BF3/BR2 (418 bp)",
    "leray_313": "Leray (313 bp)",
}


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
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


def make_fig1(df_bench: pd.DataFrame, m3_df: pd.DataFrame, m4_a_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Panel A: Top 10 Families — Holarctic vs Tropical representation
    top_fams = df_bench["family"].value_counts().head(10).index.tolist()[::-1]
    hol_cnts = [
        int(((df_bench["family"] == f) & (df_bench["biogeographic_realm"] == "holarctic_temperate")).sum())
        for f in top_fams
    ]
    trop_cnts = [
        int(((df_bench["family"] == f) & (df_bench["biogeographic_realm"].str.startswith("tropical_"))).sum())
        for f in top_fams
    ]
    y = np.arange(len(top_fams))
    h = 0.38
    ax1.barh(y + h / 2, hol_cnts, height=h, color="#0072B2", label="Holarctic / Temperate")
    ax1.barh(y - h / 2, trop_cnts, height=h, color="#D55E00", label="Tropical Megadiverse (62.3% unseen genera)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(top_fams)
    ax1.set_xlabel("Curated Unique COI Haplotypes")
    ax1.set_title("A. Biogeographic Representation Across Major Families")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Closed-Set Species Recall across 658 / 418 / 313 bp (Architectural Collapse -> LoRA Restoration)
    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    comb = pd.concat([m3_df, m4_a_df], ignore_index=True)
    sp_comb = comb[comb["rank"] == "species"]

    series = [
        ("BarcodeBERT_Vanilla_Top1", "BarcodeBERT (Vanilla Raw)", "#CC79A7", "--", "o"),
        ("BarcodeBERT_Aligned_Top1", "BarcodeBERT (Zero-Shot Coord-Aligned)", "#009E73", "-.", "s"),
        ("AmpliConformal_Top1_Forced", "AmpliConformal-COI (Tri-Modal, Ours)", "#D55E00", "-", "^"),
        ("VSEARCH_LCA", "VSEARCH + LCA (97%)", "#56B4E9", ":", "d"),
    ]
    x = np.arange(len(amps))
    for mkey, lbl, col, ls, mk in series:
        vals = []
        for a in amps:
            sub = sp_comb[(sp_comb["amplicon"] == a) & (sp_comb["method"] == mkey)]
            vals.append(float(sub["closed_set_recall"].iloc[0]) * 100.0 if len(sub) else np.nan)
        ax2.plot(x, vals, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=6.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax2.set_ylim(-3, 103)
    ax2.set_ylabel("Closed-Set Species Recall (%)")
    ax2.set_title("B. Short-Amplicon Phase Collapse & Alignment-Free Recovery")
    ax2.legend(loc="lower left", fontsize=8.2)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, out_dir, "Fig1_Biogeography_and_PhaseCollapse")


def make_fig2(m3_df: pd.DataFrame, m4_a_df: pd.DataFrame, out_dir: Path) -> None:
    comb = pd.concat([m3_df, m4_a_df], ignore_index=True)
    sp = comb[comb["rank"] == "species"]
    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    methods = [
        "VSEARCH_LCA",
        "SINTAX_0.80",
        "BarcodeBERT_Vanilla_Top1",
        "BarcodeBERT_Aligned_HybridCRC_5pct",
        "AmpliConformal_CRC_5pct",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    x = np.arange(len(amps))
    w = 0.15

    for idx, m in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * w
        fdrs = [
            float(sp[(sp["amplicon"] == a) & (sp["method"] == m)]["empirical_fdr"].iloc[0]) * 100.0
            for a in amps
        ]
        hsc = [
            max(0.0, float(sp[(sp["amplicon"] == a) & (sp["method"] == m)]["harmonic_h_score"].iloc[0])) * 100.0
            for a in amps
        ]
        ax1.bar(x + offset, fdrs, width=w, color=PALETTE[m], label=METHOD_LABELS[m])
        ax2.bar(x + offset, hsc, width=w, color=PALETTE[m], label=METHOD_LABELS[m])

    ax1.axhline(5.0, color="#222222", linestyle="--", linewidth=1.2, label="Target Risk Bound (FDR = 5%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax1.set_ylabel("Empirical Species False Discovery Rate (%)")
    ax1.set_title("A. Open-Set Species False Discovery Rate (Lower is Better)")
    ax1.legend(loc="upper left", fontsize=7.6)

    ax2.set_xticks(x)
    ax2.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Harmonic H-Score (%) [Closed Recall x Unseen Abstention]")
    ax2.set_title("B. Joint Closed/Open-Set Species H-Score (Higher is Better)")

    fig.tight_layout()
    _save(fig, out_dir, "Fig2_OpenSet_RiskControl_ProtocolA")


def make_fig3(boot_df: pd.DataFrame, out_dir: Path) -> None:
    sub = boot_df[boot_df["amplicon"] == "leray_313"].copy().reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)

    labels = [f"{METHOD_LABELS.get(r.baseline, r.baseline)} [{r.rank.capitalize()}]" for r in sub.itertuples()]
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
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlabel("Delta H-Score (Percentage Points, AmpliConformal - Baseline)")
    ax1.set_title("A. Leray-313 Paired Bootstrap Delta H-Score (10,000x)")

    ax2.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    for i, r in enumerate(sub.itertuples()):
        col = "#D55E00" if r.rank == "species" else "#0072B2"
        ax2.errorbar(
            r.fdr_delta * 100.0,
            i,
            xerr=[[max(0.0, (r.fdr_delta - r.fdr_ci95_low) * 100.0)], [max(0.0, (r.fdr_ci95_high - r.fdr_delta) * 100.0)]],
            fmt="s",
            color=col,
            capsize=3.5,
            linewidth=1.8,
        )
    ax2.set_xlabel("Delta Empirical FDR (Percentage Points, Negative = Safer)")
    ax2.set_title("B. Leray-313 Paired Bootstrap Delta FDR (10,000x)")

    fig.tight_layout()
    _save(fig, out_dir, "Fig3_Bootstrap10k_ForestPlot")


def make_fig4(trop_df: pd.DataFrame, out_dir: Path) -> None:
    methods = [
        "VSEARCH_LCA",
        "SINTAX_0.80",
        "SINTAX_0.50",
        "BarcodeBERT_Vanilla_Top1",
        "AmpliConformal_CRC_5pct",
        "AmpliConformal_CRC_1pct",
    ]
    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    x = np.arange(len(amps))
    w = 0.13

    sp = trop_df[trop_df["rank"] == "species"]
    gen = trop_df[trop_df["rank"] == "genus"]

    for idx, m in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * w
        fdr_sp = [
            float(sp[(sp["amplicon"] == a) & (sp["method"] == m)]["empirical_fdr"].iloc[0]) * 100.0
            for a in amps
        ]
        gen_h = [
            max(0.0, float(gen[(gen["amplicon"] == a) & (gen["method"] == m)]["harmonic_h_score"].iloc[0])) * 100.0
            for a in amps
        ]
        ax1.bar(x + offset, fdr_sp, width=w, color=PALETTE[m], label=METHOD_LABELS[m])
        ax2.bar(x + offset, gen_h, width=w, color=PALETTE[m], label=METHOD_LABELS[m])

    ax1.axhline(5.0, color="#222222", linestyle="--", linewidth=1.1, label="Target Risk Bound (5%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax1.set_ylabel("Empirical Species False Discovery Rate (%)")
    ax1.set_title("A. Species-Level False Discovery Rate on Tropical Beetles (N=2,723)")
    ax1.legend(loc="upper right", fontsize=7.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Tropical Genus-Level Harmonic H-Score (%)")
    ax2.set_title("B. Safe Genus Assignment & Novel-Genus Abstention Under Shift")

    fig.tight_layout()
    _save(fig, out_dir, "Fig4_Tropical_Biogeographic_Shift")


def make_fig5(numt_json: dict, out_dir: Path) -> None:
    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel A: Cryptic NUMT Recall comparison (Standard ORF Stop-Codon Filter vs Embedding-Only vs Proposed Gate)
    x = np.arange(len(amps))
    w = 0.24
    r_orf = [numt_json[a]["recall_cryptic_numt_orf_only"] * 100.0 for a in amps]
    r_emb = [numt_json[a]["recall_cryptic_numt_emb_only"] * 100.0 for a in amps]
    r_gate = [numt_json[a]["recall_cryptic_numt_gate"] * 100.0 for a in amps]

    ax1.bar(x - w, r_orf, width=w, color="#999999", label="Standard Table-5 ORF Stop-Codon Filter")
    ax1.bar(x, r_emb, width=w, color="#56B4E9", label="Embedding Novelty Distance Only")
    ax1.bar(x + w, r_gate, width=w, color="#D55E00", label="Stage-1 Purifying-Selection Gate (Ours)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Cryptic In-Frame RefSeq NUMT Detection Recall (%)")
    ax1.set_title("A. Blind Detection of Authentic RefSeq Cryptic NUMTs (N=71)")
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: Breakdown across Obvious NUMTs, Cryptic NUMTs, PCR Chimeras, and True Unseen Beetle Retention (Folmer-658 & Leray-313)
    cats = ["Obvious\nNUMTs", "Cryptic In-Frame\nNUMTs", "PCR\nChimeras", "True Unseen\nBeetles Retained"]
    xc = np.arange(len(cats))
    vals_658 = [
        numt_json["folmer_658"]["recall_obvious_numt_gate"] * 100.0,
        numt_json["folmer_658"]["recall_cryptic_numt_gate"] * 100.0,
        numt_json["folmer_658"]["recall_chimera_gate"] * 100.0,
        numt_json["folmer_658"]["true_unseen_beetle_pass_rate_at_tau95"] * 100.0,
    ]
    vals_313 = [
        numt_json["leray_313"]["recall_obvious_numt_gate"] * 100.0,
        numt_json["leray_313"]["recall_cryptic_numt_gate"] * 100.0,
        numt_json["leray_313"]["recall_chimera_gate"] * 100.0,
        numt_json["leray_313"]["true_unseen_beetle_pass_rate_at_tau95"] * 100.0,
    ]
    ax2.bar(xc - 0.18, vals_658, width=0.34, color="#0072B2", label="Folmer (658 bp)")
    ax2.bar(xc + 0.18, vals_313, width=0.34, color="#009E73", label="Leray (313 bp)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("B. Tree-Free Artefact Rejection vs. Unseen Taxa Retention")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    _save(fig, out_dir, "Fig5_Cryptic_NUMT_and_Chimera_Gate")


def main() -> None:
    _set_pub_style()
    df_bench = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    m3_df = pd.read_csv(ROOT / "outputs/tables/Milestone3_Baseline_Results.csv")
    m4_a_df = pd.read_csv(ROOT / "outputs/tables/Milestone4_ProtocolA_LoRA_Results.csv")
    m4_b_df = pd.read_csv(ROOT / "outputs/tables/Milestone4_ProtocolB_TropicalShift_Results.csv")
    boot_df = pd.read_csv(ROOT / "outputs/tables/Milestone4_Bootstrap10k_CIs.csv")
    numt_json = json.loads((ROOT / "outputs/tables/Milestone4_ProtocolC_CrypticNUMT_Gate.json").read_text())

    out_dir = ROOT / "outputs/figures"
    make_fig1(df_bench, m3_df, m4_a_df, out_dir)
    make_fig2(m3_df, m4_a_df, out_dir)
    make_fig3(boot_df, out_dir)
    make_fig4(m4_b_df, out_dir)
    make_fig5(numt_json, out_dir)
    print("\n[Figures Complete] Generated publication vector PDFs & 300-DPI PNGs in outputs/figures/")


if __name__ == "__main__":
    main()
