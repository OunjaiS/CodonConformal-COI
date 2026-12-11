"""Fetches Protocol D External Wet-Lab Short-Amplicon COI & PCR-Coamplified NUMT Validation Set from NCBI GenBank.

Builds `data/processed/coleoptera_wetlab_external_validation_v4.parquet` containing:
  1. `wetlab_short_amplicon`: Authentic wet-lab short-read / Illumina / mini-barcode Coleoptera COI amplicons
     (`295-435 bp` raw deposited length, never sliced in silico from 658 bp!), carrying verified binomial
     taxonomy mapped cleanly onto the 73 Coleoptera families and 100% disjoint from `coleoptera_coi_benchmark_v1.parquet`.
  2. `wetlab_pcr_numt_cryptic` & `wetlab_pcr_numt_obvious`: Authentic wet-lab PCR-coamplified Coleoptera COI
     nuclear pseudogenes / NUMTs deposited in NCBI GenBank by experimental barcoding studies.
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import re
import sys

from Bio import SeqIO
from Bio.Seq import Seq
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.lib.data import ncbi_eutils  # noqa: E402
from experiments.lib.data.amplicon_slicer import TRIBOLIUM_FOLMER_219AA, _ALIGNER, translate_table5_safe  # noqa: E402


#: Entrez queries for Protocol D (also listed in the Supporting Information guide, Table S4).
QUERY_SHORT_SEQUENCING = (
    'Coleoptera[Organism] AND (COI[Title] OR COX1[Title] OR CO1[Title] OR "cytochrome c oxidase subunit I"[Title] '
    'OR "cytochrome oxidase subunit 1"[Title]) '
    'AND (Illumina[All Fields] OR MiSeq[All Fields] OR HiSeq[All Fields] OR NovaSeq[All Fields] '
    'OR metabarcoding[All Fields] OR amplicon[All Fields] OR minibarcode[All Fields] OR "mini-barcode"[All Fields] OR Leray[All Fields]) '
    'NOT "sp."[Organism] NOT "gen."[Organism] NOT environmental[All Fields] '
    'NOT pseudogene[All Fields] NOT numt[All Fields] NOT "nuclear copy"[All Fields] AND 295:435[SLEN]'
)
QUERY_SHORT_MINIBARCODE = (
    'Coleoptera[Organism] AND (COI[Title] OR COX1[Title] OR "cytochrome c oxidase subunit I"[Title]) '
    'NOT "sp."[Organism] NOT "gen."[Organism] NOT environmental[All Fields] NOT BOLD[Organism] '
    'NOT pseudogene[All Fields] NOT numt[All Fields] NOT "nuclear copy"[All Fields] AND 300:340[SLEN]'
)
QUERY_PCR_PSEUDOGENE = (
    'Coleoptera[Organism] AND (COI[Title] OR COX1[Title] OR CO1[Title] OR "cytochrome oxidase subunit I"[Title] '
    'OR "cytochrome c oxidase subunit I"[Title] OR "cytochrome c oxidase subunit 1"[Title]) '
    'AND (pseudogene[All Fields] OR "nuclear copy"[All Fields] OR numt[All Fields] OR "nuclear mitochondrial"[All Fields]) '
    'NOT PREDICTED[Title] NOT "subunit II"[Title] NOT COII[Title] AND 260:680[SLEN]'
)


def _check_folmer_coi_homolog(seq: str, min_codons: int = 75) -> tuple[bool, int, bool]:
    """Verifies `seq` is a genuine COI-5P Folmer-region homolog and returns (is_coi, min_stops, has_frameshift)."""
    clean = "".join(c for c in seq.upper() if c in "ACGTRYSWKMBDHVN")
    if len(clean) < 240:
        return False, 99, True
    best = None
    for s_cand in (clean, str(Seq(clean).reverse_complement())):
        for frame in (0, 1, 2):
            prot, stops = translate_table5_safe(s_cand, frame=frame)
            if len(prot) < min_codons:
                continue
            aln = _ALIGNER.align(TRIBOLIUM_FOLMER_219AA, prot)[0]
            tb, qb = aln.aligned
            if not len(tb):
                continue
            ts, te = int(tb[0][0]), int(tb[-1][1])
            qs, qe = int(qb[0][0]), int(qb[-1][1])
            span = te - ts
            if span < min_codons:
                continue
            has_gap = (qe - qs) != span or len(tb) > 1
            sc = float(aln.score)
            if best is None or sc > best[0]:
                best = (sc, stops, has_gap, span)
    if best is None or best[0] < 65.0:
        return False, 99, True
    return True, int(best[1]), bool(best[2])


def _contained_in(seq: str, haplotypes: str) -> bool:
    """True if `seq`, on either strand, is an exact substring of a benchmark haplotype (`haplotypes` joined by '|')."""
    return seq in haplotypes or str(Seq(seq).reverse_complement()) in haplotypes


def _extract_gb_records(uids: list[str], batch_size: int = 150) -> list:
    recs = []
    for i in range(0, len(uids), batch_size):
        chunk = uids[i : i + batch_size]
        gb_txt = ncbi_eutils.efetch("nuccore", ",".join(chunk), rettype="gb", retmode="text")
        if not gb_txt:
            continue
        for rec in SeqIO.parse(StringIO(gb_txt), "genbank"):
            recs.append(rec)
    return recs


def main() -> None:
    bench = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    existing_acc = set(bench["accession"].str.split(".").str[0])
    # Joined full-length haplotypes: short records must not be exact substrings of any Protocol A-C sequence
    existing_haplotypes = "|".join(bench["folmer_658"])
    known_families = set(bench["family"].unique())

    # 1. Fetch real wet-lab Illumina / short-amplicon / mini-barcode Coleoptera COI records (295-435 bp) with strict binomials
    uids_ngs, tot_ngs = ncbi_eutils.esearch("nuccore", QUERY_SHORT_SEQUENCING, retmax=1800)
    uids_mini, tot_mini = ncbi_eutils.esearch("nuccore", QUERY_SHORT_MINIBARCODE, retmax=1200)
    uids_short = list(dict.fromkeys(uids_ngs + uids_mini))
    print(f"[Protocol D Fetch] Wet-lab short COI candidates: ngs_tot={tot_ngs}, mini313_tot={tot_mini}, fetching {len(uids_short)} unique UIDs...", flush=True)
    gb_short = _extract_gb_records(uids_short)

    bad_tokens = ("sp.", "spp.", "gen.", "cf.", "aff.", "nr.", "complex", "group", "indet", "unidentified", "environmental", "bold", "bin", "hybrid")
    bad_epithets = {"sp", "spp", "gen", "cf", "aff", "nr", "complex", "group", "indet", "unidentified"}
    rows = []
    seen_seq = set()

    for rec in gb_short:
        acc_base = rec.id.split(".")[0]
        if acc_base in existing_acc:
            continue
        seq = str(rec.seq).upper().strip("N")
        if not (295 <= len(seq) <= 435) or seq in seen_seq or _contained_in(seq, existing_haplotypes):
            continue
        if sum(1 for c in seq if c not in "ACGT") > 2:
            continue
        org = (rec.annotations.get("organism") or "").strip()
        tax_list = rec.annotations.get("taxonomy") or []
        org_low = org.lower()
        if not org or any(tok in org_low for tok in bad_tokens) or any(ch.isdigit() for ch in org):
            continue
        parts = org.split()
        if len(parts) < 2:
            continue
        genus, epithet = parts[0], parts[1]
        fams = [t for t in tax_list if t in known_families]
        if not fams:
            continue
        family = fams[0]
        if genus == family or genus.endswith(("idae", "inae", "ini", "oidea", "ina")):
            continue
        if not re.fullmatch(r"[A-Z][a-z]{2,}", genus) or not re.fullmatch(r"[a-z]{3,}", epithet) or epithet in bad_epithets:
            continue
        species = f"{genus} {epithet}"
        desc_low = (rec.description or "").lower()
        if "pseudogene" in desc_low or "nuclear" in desc_low or "coii" in desc_low or "unverified" in desc_low:
            continue

        is_coi, stops, has_gap = _check_folmer_coi_homolog(seq, min_codons=85)
        if not is_coi or stops > 0 or has_gap:
            continue

        seen_seq.add(seq)
        rows.append(
            {
                "accession": rec.id,
                "record_type": "wetlab_short_amplicon",
                "family": family,
                "genus": genus,
                "species": species,
                "length_bp": len(seq),
                "description": rec.description[:140],
                "sequence": seq,
            }
        )
        if len(rows) >= 1100:
            break

    print(f"  -> Curated {len(rows)} unique verified wet-lab short-amplicon COI records across {len({r['species'] for r in rows})} species!", flush=True)

    # 2. Fetch authentic wet-lab PCR-coamplified Coleoptera COI nuclear pseudogenes / NUMTs
    uids_numt, tot_numt = ncbi_eutils.esearch("nuccore", QUERY_PCR_PSEUDOGENE, retmax=500)
    print(f"[Protocol D Fetch] Wet-lab PCR-coamplified COI pseudogene candidates: total={tot_numt}, fetching {len(uids_numt)}...", flush=True)
    gb_numt = _extract_gb_records(uids_numt)

    n_pcr_cryp, n_pcr_obv = 0, 0
    for rec in gb_numt:
        seq = str(rec.seq).upper().strip("N")
        if not (260 <= len(seq) <= 680) or seq in seen_seq or _contained_in(seq, existing_haplotypes):
            continue
        if seq.count("N") / len(seq) > 0.02:
            continue
        # Verify record is genuinely annotated as a pseudogene / nuclear copy (not just citing a NUMT paper!)
        has_pseudo_feat = any(("pseudo" in f.qualifiers or "pseudogene" in f.qualifiers) for f in rec.features)
        desc_low = (rec.description or "").lower()
        notes_blob = " ".join(
            " ".join(str(v) for vals in f.qualifiers.values() for v in vals) for f in rec.features
        ).lower()
        is_explicit_numt = (
            has_pseudo_feat
            or any(k in desc_low for k in ("pseudogene", "nuclear copy", "numt", "nuclear pseudogene", "nonfunctional"))
            or any(k in notes_blob for k in ("numt", "nuclear copy", "nuclear pseudogene", "mitochondrial-like"))
        )
        if not is_explicit_numt or "subunit ii" in desc_low or "coii" in desc_low:
            continue

        is_coi, stops, has_gap = _check_folmer_coi_homolog(seq, min_codons=75)
        if not is_coi:
            continue

        org = (rec.annotations.get("organism") or "Coleoptera").strip()
        tax_list = rec.annotations.get("taxonomy") or []
        fams = [t for t in tax_list if t in known_families]
        family = fams[0] if fams else "Coleoptera"
        cat = "wetlab_pcr_numt_cryptic" if (stops == 0 and not has_gap) else "wetlab_pcr_numt_obvious"
        if cat == "wetlab_pcr_numt_cryptic":
            n_pcr_cryp += 1
        else:
            n_pcr_obv += 1
        seen_seq.add(seq)
        rows.append(
            {
                "accession": rec.id,
                "record_type": cat,
                "family": family,
                "genus": org.split()[0] if org else "",
                "species": org,
                "length_bp": len(seq),
                "description": rec.description[:140],
                "sequence": seq,
            }
        )

    out_df = pd.DataFrame(rows)
    out_pq = ROOT / "data/processed/coleoptera_wetlab_external_validation_v4.parquet"
    out_df.to_parquet(out_pq, index=False)
    print(
        f"\n[Protocol D Dataset Saved] {out_pq}\n"
        f"  Wet-Lab Short-Amplicon COI (295-435 bp): {(out_df['record_type']=='wetlab_short_amplicon').sum()}\n"
        f"  Wet-Lab PCR-Coamplified COI NUMTs:       {n_pcr_cryp + n_pcr_obv} ({n_pcr_cryp} cryptic in-frame, {n_pcr_obv} obvious)",
        flush=True,
    )


if __name__ == "__main__":
    main()
