"""Definitive V3 Publication-Grade Figure Suite (Figures 1-6) for the CodonConformal-COI study.

Generates vector PDFs + 300-DPI PNGs in `outputs/figures/` using the Okabe-Ito colorblind-safe palette.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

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
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.90,
            "legend.edgecolor": "none",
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.1))
    bio_df = df_bench[df_bench["biogeographic_realm"].str.startswith(("holarctic_", "tropical_"), na=False)]
    top_fams = bio_df["family"].value_counts().head(10).index.tolist()[::-1]
    hol = [int(((bio_df["family"] == f) & (bio_df["biogeographic_realm"] == "holarctic_temperate")).sum()) for f in top_fams]
    trop = [int(((bio_df["family"] == f) & (bio_df["biogeographic_realm"].str.startswith("tropical_"))).sum()) for f in top_fams]
    y = np.arange(len(top_fams))
    h = 0.38
    ax1.barh(y + h / 2, hol, height=h, color="#0072B2", label="Holarctic / Temperate")
    ax1.barh(y - h / 2, trop, height=h, color="#D55E00", label="Tropical (62.3% unseen genera)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(top_fams)
    ax1.set_xlabel("Geographically Annotated COI Haplotypes")
    ax1.set_title("(a) Biogeographic Disparity Across Top 10 Sampled Families")
    ax1.legend(loc="lower right", fontsize=8.0)

    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    sp = res_a[res_a["rank"] == "species"]
    series = [
        ("BarcodeBERT_Vanilla_Top1", "BarcodeBERT (Vanilla, Full-Length Reference)", "#CC79A7", "--", "o"),
        ("BarcodeBERT_PSSM_Aligned_Top1", "BarcodeBERT (Zero-Shot PSSM-Anchored)", "#009E73", "-.", "s"),
        ("CoordLoRA_BarcodeBERT_Top1", "Coord-LoRA BarcodeBERT (LoRA Fine-Tuned)", "#0072B2", "--", "v"),
        ("CodonConformal_Top1_Blind", "CodonConformal-COI (Codon-Explicit Blind, Ours)", "#D55E00", "-", "^"),
        ("VSEARCH_LCA", "VSEARCH + LCA (97% Cutoff)", "#56B4E9", ":", "d"),
    ]
    x = np.arange(len(amps))
    for mkey, lbl, col, ls, mk in series:
        vals = [max(0.0, float(sp[(sp["amplicon"] == a) & (sp["method"] == mkey)]["closed_set_recall"].iloc[-1])) * 100.0 for a in amps]
        ax2.plot(x, vals, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=6.2)
    wm_path = ROOT / "outputs/tables/V7_WindowMatched_BarcodeBERT_Control.csv"
    if wm_path.exists():
        wm = pd.read_csv(wm_path)
        wm = wm[(wm["reference_condition"] == "window_matched_reference") & (wm["rank"] == "species")]
        wm_vals = [float(wm[wm["window"] == a]["closed_set_recall"].iloc[0]) * 100.0 for a in amps]
        ax2.plot(x, wm_vals, label="BarcodeBERT (Vanilla, Window-Matched Reference)", color="#CC79A7", linestyle="none",
                 marker="D", markerfacecolor="white", markeredgewidth=1.6, markersize=7.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax2.set_ylim(-4, 152)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Closed-Set Species Recall (%)")
    ax2.set_title("(b) Reference-Window Dependence & Blind Recovery")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 1.00), fontsize=7.4)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir, "Fig1_Biogeography_and_PhaseCollapse")


def make_fig2(res_a: pd.DataFrame, diag_json: dict, out_dir: Path) -> None:
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(14.6, 4.4))

    curves = diag_json["aurc_curves"]
    sp_series = [
        ("CodonConformal_species", "CodonConformal-COI (Ours)", "#D55E00", "-"),
        ("VSEARCH_species", "Calibrated-VSEARCH", "#56B4E9", "-."),
        ("RDP_species", "Calibrated-RDP 8-mer", "#009E73", ":"),
        ("SINTAX_species", "Calibrated-SINTAX", "#E69F00", "--"),
    ]
    if "CoordLoRA_species" in curves:
        sp_series.insert(1, ("CoordLoRA_species", "Coord-LoRA BarcodeBERT", "#0072B2", "--"))
    for key, base_lbl, col, ls in sp_series:
        if key not in curves:
            continue
        pts = curves[key]["points"]
        lbl = f"{base_lbl} [AURC={curves[key]['aurc']:.3f}]"
        ax0.plot([p["coverage"] * 100 for p in pts], [p["fdr"] * 100 for p in pts], label=lbl, color=col, linestyle=ls, linewidth=2.0)
    ax0.axhline(5.0, color="#222222", linestyle=":", linewidth=1.1, label="Target Risk (FDR = 5%)")
    ax0.set_xlabel("Assigned Query Coverage (%)")
    ax0.set_ylabel("Empirical False Discovery Rate (%)")
    ax0.set_ylim(-1, 62)
    ax0.set_title("(a) Leray-313 Risk-Coverage (Species)")
    ax0.legend(loc="lower right", bbox_to_anchor=(0.99, 0.12), fontsize=6.9)
    ax0.grid(alpha=0.25)

    for key, lbl, col, ls in [
        ("CodonConformal_genus", f"CodonConformal-COI (Ours) [AURC={curves['CodonConformal_genus']['aurc']:.3f}]", "#D55E00", "-"),
        ("CoordLoRA_genus", f"Coord-LoRA BarcodeBERT [AURC={curves['CoordLoRA_genus']['aurc']:.3f}]", "#0072B2", "--"),
        ("VSEARCH_genus", f"Calibrated-VSEARCH [AURC={curves['VSEARCH_genus']['aurc']:.3f}]", "#56B4E9", "-."),
        ("RDP_genus", f"Calibrated-RDP 8-mer [AURC={curves['RDP_genus']['aurc']:.3f}]", "#009E73", ":"),
        ("SINTAX_genus", f"Calibrated-SINTAX [AURC={curves['SINTAX_genus']['aurc']:.3f}]", "#E69F00", "--"),
    ]:
        pts = curves[key]["points"]
        ax1.plot([p["coverage"] * 100 for p in pts], [p["fdr"] * 100 for p in pts], label=lbl, color=col, linestyle=ls, linewidth=2.0)
    ax1.axhline(5.0, color="#222222", linestyle=":", linewidth=1.1, label="Target Risk (FDR = 5%)")
    ax1.set_xlabel("Assigned Query Coverage (%)")
    ax1.set_ylabel("Empirical False Discovery Rate (%)")
    ax1.set_ylim(-1, 38)
    ax1.set_title("(b) Leray-313 Risk-Coverage (Genus)")
    ax1.legend(loc="upper left", fontsize=7.1)
    ax1.grid(alpha=0.25)

    cats = ["Leray-313\nSpecies", "Leray-313\nGenus", "Folmer-658\nSpecies", "Folmer-658\nGenus"]
    pairs = [("leray_313", "species"), ("leray_313", "genus"), ("folmer_658", "species"), ("folmer_658", "genus")]
    xc = np.arange(len(cats))
    w = 0.165
    bar_methods = [
        ("VSEARCH_CRC_5pct", "Calibrated-VSEARCH (5%)", "#56B4E9"),
        ("RDP_CRC_5pct", "Calibrated-RDP 8-mer (5%)", "#009E73"),
        ("SINTAX_CRC_5pct", "Calibrated-SINTAX (5%)", "#E69F00"),
        ("CoordLoRA_BarcodeBERT_CRC_5pct", "Coord-LoRA BarcodeBERT (5%)", "#0072B2"),
        ("CodonConformal_CRC_5pct", "CodonConformal-COI (5%, Ours)", "#D55E00"),
    ]
    for j, (mkey, lbl, col) in enumerate(bar_methods):
        vals = [
            max(0.0, float(res_a[(res_a["amplicon"] == a) & (res_a["rank"] == r) & (res_a["method"] == mkey)]["harmonic_h_score"].iloc[-1])) * 100.0
            for a, r in pairs
        ]
        xpos = xc + (j - 2) * w
        ax2.bar(xpos, vals, width=w, color=col, label=lbl)
        for xp, vp in zip(xpos, vals, strict=True):
            if vp < 0.5:
                ax2.text(xp, 1.4, "0", ha="center", va="bottom", fontsize=6.4, color="#555555")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.4)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Harmonic H-Score (%) Under 5% Target Calibration")
    ax2.set_title("(c) Open-Set H-Score (0 = Complete Abstention)")
    ax2.legend(loc="upper left", fontsize=6.9, ncol=1)
    fig.tight_layout()
    _save(fig, out_dir, "Fig2_OpenSet_RiskControl_ProtocolA")


def make_fig3(boot_df: pd.DataFrame, ab_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    sub_313 = boot_df[boot_df["amplicon"] == "leray_313"]
    ordered_pairs = [
        ("VSEARCH_LCA", "species", "VSEARCH+LCA (Uncalib., FDR=11.3%) [Species]"),
        ("SINTAX_0.80", "species", "SINTAX 0.80 (Uncalib., FDR=18.3%) [Species]"),
        ("RDP_0.80", "species", "RDP 0.80 (Uncalib., FDR=20.4%) [Species]"),
        ("VSEARCH_CRC_5pct", "species", "Calibrated-VSEARCH (5% Target, H=0) [Species]"),
        ("VSEARCH_CRC_5pct", "genus", "Calibrated-VSEARCH (5% Target) [Genus]"),
        ("SINTAX_CRC_5pct", "genus", "Calibrated-SINTAX (5% Target) [Genus]"),
        ("RDP_CRC_5pct", "genus", "Calibrated-RDP 8-mer (5% Target) [Genus]"),
        ("CoordLoRA_BarcodeBERT_CRC_5pct", "genus", "Coord-LoRA BarcodeBERT (5% Target) [Genus]"),
    ]
    rows_plot = []
    for bname, rk, disp in ordered_pairs:
        m = sub_313[(sub_313["baseline"] == bname) & (sub_313["rank"] == rk)]
        if len(m):
            rows_plot.append((disp, rk, bname.endswith("5pct"), m.iloc[-1]))

    y = np.arange(len(rows_plot))
    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax1.axhline(2.5, color="#888888", linestyle=":", linewidth=1.0)
    for i, (_disp, rk, is_cal, r) in enumerate(rows_plot):
        col = "#7F7F7F" if not is_cal else ("#D55E00" if rk == "species" else "#0072B2")
        ax1.errorbar(
            r["h_score_delta"] * 100.0,
            i,
            xerr=[[max(0.0, (r["h_score_delta"] - r["h_score_ci95_low"]) * 100.0)], [max(0.0, (r["h_score_ci95_high"] - r["h_score_delta"]) * 100.0)]],
            fmt="o",
            color=col,
            capsize=3.2,
            linewidth=1.7,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in rows_plot], fontsize=7.6)
    ax1.set_xlabel("Delta H-Score (Percentage Points, CodonConformal - Comparator)")
    ax1.set_title("(a) Leray-313 Paired Cluster-Bootstrap 95% CIs (10,000x)")
    ax1.grid(axis="x", alpha=0.25)

    stages = [
        "1_NT_Overall_Only",
        "2_Codon_Pos12_Pos3_Split",
        "3_Plus_Table5_AA",
        "4_CodonConformal_Full_GPUFree",
        "5_Plus_Frozen_BarcodeBERT",
        "6_Plus_CoordLoRA_BarcodeBERT",
    ]
    st_lbls = [
        "A1: Overall\nNT",
        "A2: + Codon\nPos12/3",
        "A3: + Table-5\nAA",
        "A4: + 8-mer\n(Full Model)",
        "A5: + Frozen\nBERT (29.1M)",
        "A6: + LoRA\nBERT (29.1M)",
    ]
    xa = np.arange(len(stages))
    sub_ab = ab_df[ab_df["amplicon"] == "leray_313"]
    sp_h = [float(sub_ab[(sub_ab["ablation_stage"] == s) & (sub_ab["rank"] == "species")]["crc5_harmonic_h_score"].iloc[0]) * 100 for s in stages]
    gn_h = [float(sub_ab[(sub_ab["ablation_stage"] == s) & (sub_ab["rank"] == "genus")]["crc5_harmonic_h_score"].iloc[0]) * 100 for s in stages]
    ax2.plot(xa, sp_h, marker="o", linewidth=2.1, color="#D55E00", label="Species H-Score (5% Target Calibration)")
    ax2.plot(xa, gn_h, marker="s", linewidth=2.1, color="#0072B2", label="Genus H-Score (5% Target Calibration)")
    ax2.axvline(3.5, color="#009E73", linestyle=":", linewidth=1.4, label="Non-Neural (A1-A4) vs. Neural (A5-A6)")
    ax2.set_xticks(xa)
    ax2.set_xticklabels(st_lbls, fontsize=7.6)
    ax2.set_ylim(max(0.0, min(sp_h + gn_h) - 8), min(100.0, max(sp_h + gn_h) + 8))
    ax2.set_ylabel("Harmonic H-Score (%) on Leray-313")
    ax2.set_title("(b) Component Ablation (A1-A6): Codon vs. Neural Features")
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), fontsize=7.2)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir, "Fig3_Bootstrap10k_and_Ablation")


def make_fig4(trop_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    x = np.arange(len(amps))
    w = 0.22
    gen = trop_df[trop_df["rank"] == "genus"]

    for j, (mkey, lbl, col) in enumerate([
        ("VSEARCH_LCA", "VSEARCH + LCA (90% Genus)", "#56B4E9"),
        ("CodonConformal_StandardCRC_5pct", "CodonConformal (Unadjusted Holarctic 5% Target)", "#E69F00"),
        ("CodonConformal_PriorShiftCRC_5pct", "CodonConformal (EM Shift 5% Target, Ours)", "#009E73"),
    ]):
        fdrs = [float(gen[(gen["amplicon"] == a) & (gen["method"] == mkey)]["empirical_fdr"].iloc[-1]) * 100.0 for a in amps]
        ax1.bar(x + (j - 1) * w, fdrs, width=w, color=col, label=lbl)
    ax1.axhline(5.0, color="#222222", linestyle="--", linewidth=1.2, label="5% Target Risk Reference")
    ax1.set_xticks(x)
    ax1.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax1.set_ylabel("Empirical Tropical Genus FDR (%)")
    ax1.set_title("(a) Unlabeled Prior-Shift Correction Under Tropical Shift")
    ax1.legend(loc="upper left", fontsize=7.7)

    sub_l = trop_df[trop_df["amplicon"] == "leray_313"]
    m_list = [
        ("VSEARCH_LCA", "VSEARCH + LCA", "#56B4E9"),
        ("SINTAX_0.80", "SINTAX (0.80)", "#E69F00"),
        ("RDP_0.80", "RDP 8-mer (0.80)", "#CC79A7"),
        ("CodonConformal_StandardCRC_5pct", "CodonConformal (Unadjusted Holarctic 5% Target)", "#D55E00"),
        ("CodonConformal_PriorShiftCRC_5pct", "CodonConformal (EM Shift 5% Target)", "#009E73"),
    ]
    xr = np.arange(2)
    for j, (mk, lbl, col) in enumerate(m_list):
        vals = [
            max(0.0, float(sub_l[(sub_l["method"] == mk) & (sub_l["rank"] == rk)]["harmonic_h_score"].iloc[-1])) * 100.0
            for rk in ("genus", "family")
        ]
        ax2.bar(xr + (j - 2) * 0.16, vals, width=0.16, color=col, label=lbl)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(["Tropical Genus Backoff\n(62.3% Unseen Genera)", "Tropical Family Backoff\n(Leray-313, N=2,723)"])
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Harmonic H-Score (%)")
    ax2.set_title("(b) Hierarchical Assignment on Tropical Dark Taxa (Leray-313)")
    ax2.legend(loc="upper left", fontsize=7.9)
    fig.tight_layout()
    _save(fig, out_dir, "Fig4_Tropical_Biogeographic_Shift")


def make_fig5(numt_json: dict, out_dir: Path) -> None:
    amps = ["folmer_658", "bf3_br2_418", "leray_313"]
    wins = numt_json["windows"]
    n_gen = numt_json["n_genomes_scanned"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    x = np.arange(len(amps))
    w = 0.20
    r_orf = [wins[a]["recall_cryptic_numt_orf_only"] * 100.0 for a in amps]
    r_uch = [wins[a]["recall_cryptic_numt_orf_plus_uchime"] * 100.0 for a in amps]
    r_all = [wins[a]["recall_cryptic_numt_ours_overall"] * 100.0 for a in amps]
    r_noh = [wins[a]["recall_cryptic_numt_ours_leave_harmonia_out"] * 100.0 for a in amps]

    ax1.bar(x - 1.5 * w, r_orf, width=w, color="#999999", label="Table-5 ORF Stop/Frameshift Filter (0%)")
    ax1.bar(x - 0.5 * w, r_uch, width=w, color="#56B4E9", label="ORF Filter + VSEARCH UCHIME-ref")
    ax1.bar(x + 0.5 * w, r_all, width=w, color="#009E73", label=f"PSSM+GC1/2 Gate (All {n_gen}-Genome Cryptic NUMTs)")
    ax1.bar(x + 1.5 * w, r_noh, width=w, color="#D55E00", label="PSSM+GC1/2 Gate (Hosts Other Than $\\it{H.}$ $\\it{axyridis}$)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([AMP_LABELS[a] for a in amps])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Cryptic In-Frame Nuclear NUMT Recall (%)")
    ax1.set_title(f"(a) Zero-Shot Cryptic NUMT Detection ({n_gen} Beetle Genomes)")
    ax1.legend(loc="upper right", fontsize=7.2)

    cats = ["Obvious\nNUMTs", "Cryptic In-Frame\nNUMTs", "PCR\nChimeras", "True Unseen\nmtDNA Retained"]
    xc = np.arange(len(cats))
    v658 = [
        wins["folmer_658"]["recall_obvious_numt_ours"] * 100.0,
        wins["folmer_658"]["recall_cryptic_numt_ours_overall"] * 100.0,
        wins["folmer_658"]["recall_chimera_ours"] * 100.0,
        wins["folmer_658"]["true_unseen_beetle_retention_ours"] * 100.0,
    ]
    v313 = [
        wins["leray_313"]["recall_obvious_numt_ours"] * 100.0,
        wins["leray_313"]["recall_cryptic_numt_ours_overall"] * 100.0,
        wins["leray_313"]["recall_chimera_ours"] * 100.0,
        wins["leray_313"]["true_unseen_beetle_retention_ours"] * 100.0,
    ]
    u313 = [
        wins["leray_313"]["recall_obvious_numt_orf_only"] * 100.0,
        wins["leray_313"]["recall_cryptic_numt_orf_plus_uchime"] * 100.0,
        wins["leray_313"]["recall_chimera_orf_plus_uchime"] * 100.0,
        wins["leray_313"]["true_unseen_beetle_retention_orf_plus_uchime"] * 100.0,
    ]
    ax2.bar(xc - 0.24, u313, width=0.24, color="#56B4E9", label="ORF + VSEARCH UCHIME-ref (Leray-313)")
    ax2.bar(xc, v313, width=0.24, color="#009E73", label="Unified Artefact Gate (Leray-313, Ours)")
    ax2.bar(xc + 0.24, v658, width=0.24, color="#0072B2", label="Unified Artefact Gate (Folmer-658, Ours)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 132)
    ax2.set_ylabel("Detection / Retention Rate (%)")
    ax2.set_title("(b) Pre-Phylogenetic Artefact Gate vs. ORF + UCHIME-ref")
    ax2.legend(loc="upper center", fontsize=7.2, ncol=1)
    fig.tight_layout()
    _save(fig, out_dir, "Fig5_Cryptic_NUMT_and_Chimera_Gate")


def make_fig6(fam_df: pd.DataFrame, noise_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))
    f_sorted = fam_df.sort_values("genus_h_score", ascending=True).reset_index(drop=True)
    y = np.arange(len(f_sorted))
    ax1.barh(y + 0.18, f_sorted["species_h_score"] * 100.0, height=0.34, color="#D55E00", label="Species H-Score (5% Target)")
    ax1.barh(y - 0.18, f_sorted["genus_h_score"] * 100.0, height=0.34, color="#0072B2", label="Genus H-Score (5% Target)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r.family} (n={r.n_test_queries})" for r in f_sorted.itertuples()], fontsize=8.1)
    ax1.set_xlim(0, 106)
    ax1.set_ylim(-0.6, len(f_sorted) + 1.1)
    ax1.set_xlabel("Harmonic H-Score (%) on Leray-313")
    ax1.set_title("(a) Taxonomic Performance Across 12 Sampled Families")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.6)

    conds = ["Clean_Leray_313", "Jitter_6bp_Noise_0.5pct", "Jitter_6bp_Noise_1.0pct"]
    clbls = ["Clean\nLeray-313", "±6 bp Primer Jitter\n+ 0.5% Base Error", "±6 bp Primer Jitter\n+ 1.0% Base Error"]
    xn = np.arange(len(conds))
    sp_n = [float(noise_df[(noise_df["condition"] == c) & (noise_df["rank"] == "species")]["harmonic_h_score"].iloc[0]) * 100 for c in conds]
    gn_n = [float(noise_df[(noise_df["condition"] == c) & (noise_df["rank"] == "genus")]["harmonic_h_score"].iloc[0]) * 100 for c in conds]
    sp_fdr = [float(noise_df[(noise_df["condition"] == c) & (noise_df["rank"] == "species")]["empirical_fdr"].iloc[0]) * 100 for c in conds]

    ax2.bar(xn - 0.22, sp_n, width=0.22, color="#D55E00", label="Species H-Score (%)")
    ax2.bar(xn, gn_n, width=0.22, color="#0072B2", label="Genus H-Score (%)")
    ax2.bar(xn + 0.22, sp_fdr, width=0.22, color="#009E73", label="Empirical Species FDR (%)")
    ax2.axhline(5.0, color="#222222", linestyle="--", linewidth=1.1, label="5% Target Risk Reference")
    ax2.set_xticks(xn)
    ax2.set_xticklabels(clbls, fontsize=8.3)
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Blind Anchoring Under Primer Jitter & Base Noise")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.4)
    fig.tight_layout()
    _save(fig, out_dir, "Fig6_Family_ErrorAnalysis_and_NoiseRobustness")


def make_fig7(wl_tax: pd.DataFrame, wl_sum: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    def _g(m: str, r: str, col: str) -> float:
        return max(0.0, float(wl_tax[(wl_tax["method"] == m) & (wl_tax["rank"] == r)][col].iloc[-1])) * 100.0

    # Panel A: Separate colors for CodonConformal Blind Top-1 (Recall, groups 0-1) vs EM 5% Target (FDR, groups 2-3) (resolves N9)
    cats_a = ["Closed-Set\nGenus Recall", "Closed-Set\nFamily Recall", "Open-Set\nSpecies FDR (↓)", "Open-Set\nGenus FDR (↓)"]
    xa = np.arange(len(cats_a))
    w = 0.19
    base_series = [
        ("BarcodeBERT (Raw 4-mer)", "#CC79A7", [_g("BarcodeBERT_Vanilla_Top1", "genus", "closed_set_recall"), _g("BarcodeBERT_Vanilla_Top1", "family", "closed_set_recall"), _g("BarcodeBERT_Vanilla_Top1", "species", "empirical_fdr"), _g("BarcodeBERT_Vanilla_Top1", "genus", "empirical_fdr")]),
        ("VSEARCH + LCA (97/90%)", "#56B4E9", [_g("VSEARCH_LCA", "genus", "closed_set_recall"), _g("VSEARCH_LCA", "family", "closed_set_recall"), _g("VSEARCH_LCA", "species", "empirical_fdr"), _g("VSEARCH_LCA", "genus", "empirical_fdr")]),
        ("RDP 8-mer (0.80)", "#E69F00", [_g("RDP_0.80", "genus", "closed_set_recall"), _g("RDP_0.80", "family", "closed_set_recall"), _g("RDP_0.80", "species", "empirical_fdr"), _g("RDP_0.80", "genus", "empirical_fdr")]),
    ]
    for j, (lbl, col, vals) in enumerate(base_series):
        ax1.bar(xa + (j - 1.5) * w, vals, width=w, color=col, label=lbl)
    # Slot j=3: separate color for Blind Top-1 Recall (left two groups) vs EM 5%-Target FDR (right two groups)
    ax1.bar(
        xa[:2] + 1.5 * w,
        [_g("CodonConformal_Top1_Blind", "genus", "closed_set_recall"), _g("CodonConformal_Top1_Blind", "family", "closed_set_recall")],
        width=w,
        color="#009E73",
        label="CodonConformal (Blind Top-1, Recall)",
    )
    ax1.bar(
        xa[2:] + 1.5 * w,
        [_g("CodonConformal_PriorShiftCRC_5pct", "species", "empirical_fdr"), _g("CodonConformal_PriorShiftCRC_5pct", "genus", "empirical_fdr")],
        width=w,
        color="#0072B2",
        label="CodonConformal (EM 5% Target, FDR)",
    )
    ax1.axhline(5.0, color="#222222", linestyle="--", linewidth=1.0, label="5% Target Risk Reference")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(cats_a, fontsize=8.2)
    ax1.set_ylim(0, 140)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title(f"(a) Deposited Wet-Lab Short COI Amplicons (N={wl_sum['n_wetlab_short_amplicons']:,}, {wl_sum['length_min_bp']}-{wl_sum['length_max_bp']} bp)")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.8)

    # Panel B: Pure percentages only (no AUROC*100 mixed onto % axis!) + Wilson 95% CI error bar on n=5 cryptic NUMTs
    cats_b = [
        f"All Deposited PCR\nNUMTs (n={wl_sum['n_wetlab_pcr_numts_total']})",
        f"Cryptic In-Frame\nPCR NUMTs (n={wl_sum['n_wetlab_pcr_numts_cryptic_inframe']})",
        f"Deposited Short COI\nRetained (n={wl_sum['n_wetlab_short_amplicons']:,})",
    ]
    xb = np.arange(len(cats_b))
    v_std = [
        wl_sum["wetlab_pcr_numt_total_recall_orf_plus_uchime"] * 100.0,
        wl_sum["wetlab_pcr_cryptic_numt_recall_orf_plus_uchime"] * 100.0,
        wl_sum["wetlab_short_coi_retention_orf_plus_uchime"] * 100.0,
    ]
    v_ours = [
        wl_sum["wetlab_pcr_numt_total_recall_ours"] * 100.0,
        wl_sum["wetlab_pcr_cryptic_numt_recall_ours"] * 100.0,
        wl_sum["wetlab_short_coi_retention_ours"] * 100.0,
    ]
    ax2.bar(xb - 0.18, v_std, width=0.34, color="#56B4E9", label="Table-5 ORF + VSEARCH UCHIME-ref")
    ax2.bar(xb + 0.18, v_ours, width=0.34, color="#D55E00", label="Frozen Artefact Gate (Ours)")
    if "wetlab_pcr_cryptic_numt_ci95_wilson" in wl_sum:
        n_c = wl_sum["n_wetlab_pcr_numts_cryptic_inframe"]
        pt_s = wl_sum["wetlab_pcr_cryptic_numt_recall_orf_plus_uchime"]
        bars = [
            (1.18, wl_sum["wetlab_pcr_cryptic_numt_recall_ours"], wl_sum["wetlab_pcr_cryptic_numt_ci95_wilson"]),
            (0.82, pt_s, _wilson(round(pt_s * n_c), n_c)),
        ]
        for x, pt_c, (lo_c, hi_c) in bars:
            ax2.errorbar(
                x,
                pt_c * 100.0,
                yerr=[[max(0.0, (pt_c - lo_c) * 100.0)], [max(0.0, (hi_c - pt_c) * 100.0)]],
                fmt="none",
                ecolor="#222222",
                capsize=4.0,
                linewidth=1.4,
            )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=8.2)
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Detection / Retention Rate (%)")
    ax2.set_title("(b) Frozen Artefact Gate on Deposited PCR NUMTs")
    ax2.legend(loc="upper center", fontsize=7.6)
    fig.tight_layout()
    _save(fig, out_dir, "Fig7_WetLab_External_Validation")


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% interval for k successes out of n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> None:
    _set_style()
    tdir = ROOT / "outputs/tables"
    out_dir = ROOT / "outputs/figures"
    df_bench = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    res_a = pd.read_csv(tdir / "V3_ProtocolA_Main_Results.csv")
    ab_df = pd.read_csv(tdir / "V3_Table3_Ablation_and_Foundation_Comparison.csv")
    noise_df = pd.read_csv(tdir / "V3_Noise_and_PrimerJitter_StressTest.csv")
    boot_df = pd.read_csv(tdir / "V3_Bootstrap10k_CIs.csv")
    trop_df = pd.read_csv(tdir / "V3_ProtocolB_TropicalShift_Results.csv")
    fam_df = pd.read_csv(tdir / "V3_Family_Error_Analysis_Leray313.csv")
    numt_json = json.loads((tdir / "V3_ProtocolC_52Genomes_NUMT_and_Chimera_Gate.json").read_text())
    diag_json = json.loads((tdir / "V3_Diagnostics_Offset_PriorShift_AURC.json").read_text())
    wl_tax = pd.read_csv(tdir / "V4_ProtocolD_WetLab_Taxonomic_Validation.csv")
    wl_sum = json.loads((tdir / "V4_ProtocolD_WetLab_Summary.json").read_text())

    make_fig1(df_bench, res_a, out_dir)
    make_fig2(res_a, diag_json, out_dir)
    make_fig3(boot_df, ab_df, out_dir)
    make_fig4(trop_df, out_dir)
    make_fig5(numt_json, out_dir)
    make_fig6(fam_df, noise_df, out_dir)
    make_fig7(wl_tax, wl_sum, out_dir)
    print("\n[V4 Figures 1-7 Complete] Saved vector PDFs & 300-DPI PNGs in outputs/figures/")


if __name__ == "__main__":
    main()
