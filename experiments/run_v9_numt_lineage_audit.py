"""Protocol C lineage audit: is the PSSM + GC1/GC2 NUMT score separating pseudogenes or ladybird lineages?

The published Protocol C (run_v4_protocols_abc.py) pooled cryptic NUMTs from 39 host species, 29 of the 72
Folmer-window loci from Harmonia axyridis (Coccinellidae). This audit, with the production gate and frozen
thresholds,
  1. re-scores the 2,330 unseen mitochondrial controls and confirms it reproduces the published retention,
  2. splits false rejection of those authentic haplotypes into Coccinellidae and all other families,
  3. scores the benchmark H. axyridis barcodes against complete H. axyridis mitogenomes from NCBI
     (data/external/harmonia_axyridis_mitogenomes_ncbi.fasta: OU611935.1, MT548777.1, KR108208.1),
  4. measures each H. axyridis cryptic NUMT's identity to its own species' mitogenome; the catalogue's
     pct_identity_mt is to the best BLAST query, which for this host is Oenopia formosana.
Output: outputs/tables/V9_NUMT_Lineage_Audit.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Align import PairwiseAligner

from codonconformal_coi.anchoring import fit_reference_profile
from codonconformal_coi.gate import calibrate_numt_threshold, has_stop_or_frameshift, numt_score, run_uchime_ref

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
WINDOWS = {"folmer_658": 500, "bf3_br2_418": 360, "leray_313": 250}
HARMONIA = "Harmonia axyridis"
LADYBIRDS = "Coccinellidae"
OWN_MT_MIN = 0.97  # barcodes at least this identical to an H. axyridis mitogenome count as authentic H. axyridis mtDNA

ALIGNER = PairwiseAligner()
ALIGNER.mode = "local"
ALIGNER.match_score = 1.0
ALIGNER.mismatch_score = -1.0
ALIGNER.open_gap_score = -5.0
ALIGNER.extend_gap_score = -2.0


def window_slice(seq: str, col: str) -> str:
    """The published Protocol C slice: first 658 bp, or the 3'-terminal 418 / 313 bp."""
    n = int(col.rsplit("_", 1)[1])
    return seq[:n] if n == 658 else seq[-n:]


def identity(a: str, b: str) -> tuple[float, float]:
    """Identity over the aligned columns of the best local alignment, and the share of ``a`` it covers."""
    aln = ALIGNER.align(a, b)[0]
    same = cols = 0
    for (s, e), (t, f) in zip(*aln.aligned, strict=True):
        same += sum(x == y for x, y in zip(a[s:e], b[t:f], strict=True))
        cols += e - s
    return same / max(cols, 1), cols / len(a)


def best_own_identity(seq: str, mitogenomes: list[str]) -> float:
    """Highest identity of ``seq`` to any strand of the given mitogenomes, over alignments covering >= 95% of it."""
    best = 0.0
    for m in mitogenomes:
        ident, cover = identity(seq, m)
        if cover >= 0.95:
            best = max(best, ident)
    return best


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    numts = pd.read_parquet(ROOT / "data/processed/coleoptera_52genomes_clean_unique_numts_v3.parquet")
    published = json.loads((TABLES / "V3_ProtocolC_52Genomes_NUMT_and_Chimera_Gate.json").read_text())["windows"]
    ref = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal = df[df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])].reset_index(drop=True)
    tst = df[df["split_global"].isin(["test_unseen_species", "test_unseen_genus"])].reset_index(drop=True)
    profile = fit_reference_profile(ref)
    ladybird = (tst["family"] == LADYBIRDS).to_numpy()

    mito = []
    for rec in SeqIO.parse(ROOT / "data/external/harmonia_axyridis_mitogenomes_ncbi.fasta", "fasta"):
        mito += [str(rec.seq).upper(), str(rec.seq.reverse_complement()).upper()]

    out: dict = {"mitogenome_accessions": ["OU611935.1", "MT548777.1", "KR108208.1"], "windows": {}}
    for col in WINDOWS:
        tau = calibrate_numt_threshold(cal[col].tolist(), profile)
        scores = np.array([numt_score(s, profile)[1] for s in tst[col]])
        chim = run_uchime_ref(ref, tst[col].tolist())["uchime_flag"].to_numpy()
        frame = np.array([has_stop_or_frameshift(s) for s in tst[col]])
        flag = frame | chim | (scores > tau)
        retention = float((~flag).mean())
        assert abs(retention - published[col]["true_unseen_beetle_retention_ours"]) < 5e-4, (col, retention)
        out["windows"][col] = {
            "tau_numt": round(float(tau), 4),
            "retention_reproduced": round(retention, 4),
            "n_mt_ladybird": int(ladybird.sum()),
            "n_mt_ladybird_rejected": int(flag[ladybird].sum()),
            "mt_ladybird_rejection": round(float(flag[ladybird].mean()), 4),
            "n_mt_other": int((~ladybird).sum()),
            "n_mt_other_rejected": int(flag[~ladybird].sum()),
            "mt_other_rejection": round(float(flag[~ladybird].mean()), 4),
        }
        print(col, out["windows"][col], flush=True)

    # Benchmark H. axyridis barcodes that match its mitogenomes, scored at 658 bp.
    tau658 = out["windows"]["folmer_658"]["tau_numt"]
    hax = df[df["species"] == HARMONIA]
    own = [
        (a, best_own_identity(s, mito), numt_score(s, profile)[1])
        for a, s in zip(hax["accession"], hax["folmer_658"], strict=True)
    ]
    authentic = [t for t in own if t[1] >= OWN_MT_MIN]
    out["harmonia_barcodes"] = {
        "n_benchmark": int(len(hax)),
        "n_matching_own_mitogenome": len(authentic),
        "n_matching_rejected_658": int(sum(t[2] > tau658 for t in authentic)),
        "low_identity_records": {a: round(i, 4) for a, i, _ in own if i < OWN_MT_MIN},
    }

    # H. axyridis Folmer-window cryptic NUMTs vs. the host's own mitogenomes.
    h = numts[numts["host_species"] == HARMONIA]
    seg = h["sequence"].map(lambda s: window_slice(s, "folmer_658"))
    cryptic = (seg.str.len() >= WINDOWS["folmer_658"]) & ~seg.map(has_stop_or_frameshift)
    hc = h[cryptic.to_numpy()]
    ids = np.array([best_own_identity(s, mito) for s in hc["sequence"]])
    out["harmonia_cryptic_numts_folmer"] = {
        "n": int(len(hc)),
        "catalogue_identity_min": float(hc["pct_identity_mt"].min()),
        "catalogue_identity_max": float(hc["pct_identity_mt"].max()),
        "catalogue_best_query": sorted(hc["best_mt_match"].unique().tolist()),
        "own_identity_min": round(float(ids.min()), 4),
        "own_identity_median": round(float(np.median(ids)), 4),
        "own_identity_max": round(float(ids.max()), 4),
        "n_own_identity_above_995": int((ids > 0.995).sum()),
        "n_scaffolds": int(hc["scaffold_id"].nunique()),
        "n_on_largest_scaffold": int(hc["scaffold_id"].value_counts().iloc[0]),
        "largest_scaffold_span_mb": round(
            float(
                (
                    hc.groupby("scaffold_id")["scaffold_end"].max() - hc.groupby("scaffold_id")["scaffold_start"].min()
                ).loc[hc["scaffold_id"].value_counts().index[0]]
            )
            / 1e6,
            1,
        ),
    }
    own_species = (
        numts["best_mt_match"].str.split("|").str[1].str.replace("_", " ").str.lower()
        == numts["host_species"].str.lower()
    )
    out["catalogue_best_query_same_species"] = {
        "n_loci": int(own_species.sum()),
        "n_hosts": int(numts.loc[own_species, "host_species"].nunique()),
        "n_loci_total": int(len(numts)),
        "n_hosts_total": int(numts["host_species"].nunique()),
    }
    print(json.dumps({k: v for k, v in out.items() if k != "windows"}, indent=1))
    (TABLES / "V9_NUMT_Lineage_Audit.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
