"""Protocol C own-species control: does the NUMT gate also reject each host's own authentic mtDNA?

V9 showed that the PSSM + GC1/GC2 gate rejects authentic Coccinellidae mtDNA, so pooled cryptic-NUMT recall
partly measures host lineage. The 2,330 mitochondrial controls of Protocol C hold own-species mtDNA for only
3 of the 39 NUMT hosts. This audit, with the production gate and frozen thresholds,
  1. reproduces the published cryptic-NUMT recall with and without Harmonia axyridis,
  2. scores each host's own COI haplotypes from NCBI (data/external/numt_host_own_species_coi_ncbi.fasta,
     fetched 2026-12-12 with the Entrez query in ENTREZ_TERM; Folmer region extracted exactly as for the
     benchmark, ORF-intact, at most 2 ambiguous bases),
  3. reports cryptic-NUMT recall in hosts whose own haplotypes the gate retains in that window (no
     lineage effect visible), in hosts whose own haplotypes it rejects, and in hosts without own haplotypes,
  4. measures each NUMT locus' identity to its host's own COI records (the catalogue's pct_identity_mt is
     to the best BLAST query, which is the host species for only 12 of 39 hosts).
Output: outputs/tables/V10_NUMT_Own_Species_Control.json and V10_NUMT_Own_Species_Per_Locus.csv
Re-fetch the NCBI records with --fetch (results can change as GenBank grows).
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.data.amplicon_slicer import anchor_and_slice_folmer  # noqa: E402
from run_v9_numt_lineage_audit import HARMONIA, WINDOWS, identity, window_slice  # noqa: E402

from codonconformal_coi.anchoring import fit_reference_profile  # noqa: E402
from codonconformal_coi.gate import (  # noqa: E402
    calibrate_numt_threshold,
    has_stop_or_frameshift,
    numt_score,
    run_uchime_ref,
)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
OWN_FASTA = ROOT / "data/external/numt_host_own_species_coi_ncbi.fasta"
ENTREZ_TERM = (
    '"{host}"[Organism] AND (COI[Gene] OR COX1[Gene] OR CO1[Gene] OR "cytochrome oxidase subunit 1"[All Fields] '
    'OR "cytochrome c oxidase subunit I"[All Fields] OR (mitochondrion[Filter] AND complete genome[Title])) '
    "NOT pseudogene[All Fields]"
)
LADYBIRD_HOSTS = {"Harmonia axyridis", "Coccinella septempunctata", "Propylea quattuordecimpunctata"}
MIN_ALIGNED_COLS = 200  # identity of a NUMT locus to an own-species record needs at least this many aligned columns


def fetch_own_species(hosts: list[str]) -> None:
    """Downloads up to 40 COI records per host from NCBI Nucleotide into OWN_FASTA."""
    eutils = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    with OWN_FASTA.open("w") as out:
        for host in hosts:
            q = {"db": "nuccore", "term": ENTREZ_TERM.format(host=host), "retmax": 40, "retmode": "json"}
            ids = json.loads(urllib.request.urlopen(eutils + "esearch.fcgi?" + urllib.parse.urlencode(q)).read())
            ids = ids["esearchresult"]["idlist"]
            time.sleep(0.4)
            if not ids:
                continue
            q = {"db": "nuccore", "id": ",".join(ids), "rettype": "fasta", "retmode": "text"}
            text = urllib.request.urlopen(eutils + "efetch.fcgi?" + urllib.parse.urlencode(q)).read().decode()
            time.sleep(0.4)
            for line in text.splitlines():
                out.write(f"{line.split()[0]} host={host.replace(' ', '_')}\n" if line.startswith(">") else line + "\n")


def own_species_haplotypes() -> pd.DataFrame:
    """Unique ORF-intact Folmer-658 haplotypes per host, extracted as in the benchmark build."""
    rows, seen = [], set()
    for rec in SeqIO.parse(OWN_FASTA, "fasta"):
        host = rec.description.split("host=")[1].replace("_", " ")
        sl = anchor_and_slice_folmer(str(rec.seq))
        if sl is None or sl.has_internal_stop or sl.internal_ambiguous_count > 2 or (host, sl.folmer_658) in seen:
            continue
        seen.add((host, sl.folmer_658))
        rows.append({"host": host, "accession": rec.id, **{c: getattr(sl, c) for c in WINDOWS}})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    numts = pd.read_parquet(ROOT / "data/processed/coleoptera_52genomes_clean_unique_numts_v3.parquet")
    if "--fetch" in sys.argv:
        fetch_own_species(sorted(numts["host_species"].unique()))
    published = json.loads((TABLES / "V3_ProtocolC_52Genomes_NUMT_and_Chimera_Gate.json").read_text())["windows"]
    ref = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal = df[df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])].reset_index(drop=True)
    profile = fit_reference_profile(ref)
    own = own_species_haplotypes()

    out: dict = {
        "own_species_fasta": OWN_FASTA.name,
        "n_ncbi_records": sum(1 for _ in SeqIO.parse(OWN_FASTA, "fasta")),
        "n_own_haplotypes": int(len(own)),
        "n_hosts_with_own_haplotypes": int(own["host"].nunique()),
        "n_hosts_total": int(numts["host_species"].nunique()),
        "windows": {},
    }
    per_locus = numts[["numt_id", "host_species"]].copy()
    per_locus["n_own_species_haplotypes"] = (
        per_locus["host_species"].map(own["host"].value_counts()).fillna(0).astype(int)
    )
    for col, min_len in WINDOWS.items():
        tau = calibrate_numt_threshold(cal[col].tolist(), profile)
        seg = numts["sequence"].map(lambda s, c=col: window_slice(s, c))
        keep = (seg.str.len() >= min_len) & ~seg.map(has_stop_or_frameshift)
        cryptic = numts[keep.to_numpy()].assign(seg=seg[keep]).reset_index(drop=True)
        chim = run_uchime_ref(ref, cryptic["seg"].tolist())["uchime_flag"].to_numpy()
        score = np.array([numt_score(s, profile)[1] for s in cryptic["seg"]])
        cryptic["flag"] = chim | (score > tau)
        no_h = cryptic["host_species"] != HARMONIA
        pub = published[col]
        assert abs(cryptic["flag"].mean() - pub["recall_cryptic_numt_ours_overall"]) < 5e-4, col
        assert abs(cryptic.loc[no_h, "flag"].mean() - pub["recall_cryptic_numt_ours_leave_harmonia_out"]) < 5e-4, col

        own_score = np.array([numt_score(s, profile)[1] for s in own[col]])
        own_chim = run_uchime_ref(ref, own[col].tolist())["uchime_flag"].to_numpy()
        own_frame = np.array([has_stop_or_frameshift(s) for s in own[col]])
        own_rej = pd.Series(own_frame | own_chim | (own_score > tau), index=own.index)
        host_rej = own_rej.groupby(own["host"]).mean()
        retained_hosts = set(host_rej[host_rej == 0].index)
        rejected_hosts = set(host_rej[host_rej > 0].index)

        def recall(mask: pd.Series, cryptic: pd.DataFrame = cryptic) -> dict:
            sub = cryptic[mask.to_numpy()]
            return {
                "n_loci": int(len(sub)),
                "n_flagged": int(sub["flag"].sum()),
                "recall": round(float(sub["flag"].mean()), 4) if len(sub) else None,
                "n_hosts": int(sub["host_species"].nunique()),
            }

        host = cryptic["host_species"]
        not_lady = ~own["host"].isin(LADYBIRD_HOSTS)
        out["windows"][col] = {
            "recall_all_reproduced": round(float(cryptic["flag"].mean()), 4),
            "recall_excl_harmonia_reproduced": round(float(cryptic.loc[no_h, "flag"].mean()), 4),
            "own_mt_retained_hosts": recall(host.isin(retained_hosts)),
            "own_mt_rejected_hosts_excl_harmonia": recall(host.isin(rejected_hosts) & no_h),
            "no_own_mt_hosts": recall(~host.isin(retained_hosts | rejected_hosts)),
            "own_mt_rejection_excl_coccinellidae": {
                "n": int(not_lady.sum()),
                "n_rejected": int(own_rej[not_lady].sum()),
                "rate": round(float(own_rej[not_lady].mean()), 4),
            },
            "own_mt_rejection_by_host": {h: round(float(v), 4) for h, v in host_rej.items()},
        }
        print(col, {k: v for k, v in out["windows"][col].items() if k != "own_mt_rejection_by_host"}, flush=True)
        flags = dict(zip(cryptic["numt_id"], cryptic["flag"], strict=True))
        per_locus[f"cryptic_{col}"] = per_locus["numt_id"].isin(flags)
        per_locus[f"gate_flag_{col}"] = per_locus["numt_id"].map(flags)
        per_locus[f"own_mt_rejected_fraction_{col}"] = per_locus["host_species"].map(host_rej).round(4)

    # Identity of every NUMT locus to its host's own Folmer-658 haplotypes (both strands).
    ids = []
    for _, r in numts.iterrows():
        best = None
        for hap in own.loc[own["host"] == r["host_species"], "folmer_658"]:
            hap = hap.strip("N")
            for strand in (hap, str(Seq(hap).reverse_complement())):
                ident, cover = identity(r["sequence"], strand)
                if cover * len(r["sequence"]) >= MIN_ALIGNED_COLS:
                    best = ident if best is None else max(best, ident)
        ids.append(best)
    numts["own_identity"] = ids
    per_locus["own_species_identity"] = [None if v is None else round(v, 4) for v in ids]
    per_locus.to_csv(TABLES / "V10_NUMT_Own_Species_Per_Locus.csv", index=False)
    with_own = numts[numts["own_identity"].notna() & (numts["host_species"] != HARMONIA)]
    out["own_identity_excl_harmonia"] = {
        "n_loci": int(len(with_own)),
        "n_hosts": int(with_own["host_species"].nunique()),
        "n_at_least_97": int((with_own["own_identity"] >= 0.97).sum()),
        "n_above_catalogue_by_1pt": int((with_own["own_identity"] * 100 - with_own["pct_identity_mt"] > 1).sum()),
        "median": round(float(with_own["own_identity"].median()), 4),
    }
    print(json.dumps(out["own_identity_excl_harmonia"]), flush=True)
    (TABLES / "V10_NUMT_Own_Species_Control.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
