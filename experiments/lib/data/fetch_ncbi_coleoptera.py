"""Disk-safe NCBI E-utilities harvester for Coleoptera Mitogenomes & Curated COI Barcodes.

Routes all NCBI queries through the official `ncbi-sequence-fetch` skill wrapper (`ncbi_fetch.py`),
which automatically loads `NCBI_API_KEY` from `~/.env` and enforces polite rate limits & retries.
"""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET

import dotenv
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.lib.data.amplicon_slicer import anchor_and_slice_folmer  # noqa: E402

NCBI_SKILL_SCRIPT = Path(
    "/Users/sarawut/.gemini/config/plugins/structural-biology/skills/ncbi_sequence_fetch/scripts/ncbi_fetch.py"
)

COI_GENE_NAMES = {
    "cox1",
    "coi",
    "co1",
    "cox-1",
    "coxi",
    "cytochrome c oxidase subunit i",
    "cytochrome oxidase subunit 1",
    "cytochrome oxidase subunit i",
}

CLEAN_BINOMIAL_RE = re.compile(r"^[A-Z][a-z]{1,30} [a-z]{2,35}$")
EXCLUDED_SPECIES_TOKENS = {"sp", "spp", "cf", "aff", "nr", "complex", "group", "hybrid", "unidentified", "environmental"}


def load_ncbi_wrapper():
    dotenv.load_dotenv(Path.home() / ".env")
    dotenv.load_dotenv()
    spec = importlib.util.spec_from_file_location("ncbi_fetch_skill", NCBI_SKILL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def normalize_clean_binomial(organism: str) -> tuple[str, str] | None:
    """Validates strict Linnaean binomial (`Genus species`), rejecting open nomenclature & codes."""
    parts = organism.strip().split()
    if len(parts) < 2:
        return None
    genus, epithet = parts[0], parts[1].rstrip(".")
    if epithet.lower() in EXCLUDED_SPECIES_TOKENS:
        return None
    cand = f"{genus} {epithet}"
    if not CLEAN_BINOMIAL_RE.match(cand):
        return None
    return genus, cand


def _parse_taxonomy_lineage(lineage_str: str, genus: str, species: str) -> dict[str, str]:
    tokens = [t.strip() for t in lineage_str.split(";") if t.strip()]
    family = next((t for t in tokens if t.endswith("idae")), "")
    subfamily = next((t for t in tokens if t.endswith("inae")), "")
    tribe = next((t for t in tokens if t.endswith("ini")), "")
    return {
        "family": family,
        "subfamily": subfamily if subfamily else f"{family}_unclassified_subfamily",
        "tribe": tribe,
        "genus": genus,
        "species": species,
    }


def _extract_cox1_from_gbseq(gbseq: ET.Element) -> tuple[str, str]:
    """Extracts full barcode record or annotated COX1 CDS sub-interval from a GenBank XML record."""
    full_seq = (gbseq.findtext("GBSeq_sequence") or "").upper()
    if not full_seq:
        return "", ""

    if len(full_seq) <= 2500:
        return full_seq, "direct_coi_record"

    for feat in gbseq.findall(".//GBFeature"):
        key = feat.findtext("GBFeature_key") or ""
        if key not in ("CDS", "gene"):
            continue
        quals: dict[str, str] = {}
        for q in feat.findall(".//GBQualifier"):
            qn = (q.findtext("GBQualifier_name") or "").lower()
            qv = (q.findtext("GBQualifier_value") or "").strip()
            if qn and qv:
                quals[qn] = qv
        gene_label = quals.get("gene", "").lower()
        prod_label = quals.get("product", "").lower()
        if gene_label in COI_GENE_NAMES or prod_label in COI_GENE_NAMES:
            loc = feat.findtext("GBFeature_location") or ""
            nums = [int(x) for x in re.findall(r"\d+", loc)]
            if len(nums) >= 2:
                start_1b, end_1b = min(nums[0], nums[-1]), max(nums[0], nums[-1])
                if 1100 <= (end_1b - start_1b + 1) <= 1850 and end_1b <= len(full_seq):
                    sub = full_seq[start_1b - 1 : end_1b]
                    if "complement" in loc:
                        from Bio.Seq import Seq

                        sub = str(Seq(sub).reverse_complement())
                    return sub, f"mitogenome_cds:{start_1b}..{end_1b}"
    return "", ""


def parse_gbxml_batch(xml_text: str, source_tier: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not xml_text:
        return rows
    try:
        root = ET.parse(io.StringIO(xml_text)).getroot()
    except ET.ParseError:
        return rows

    for gbseq in root.findall(".//GBSeq"):
        acc = (gbseq.findtext("GBSeq_primary-accession") or "").strip()
        org = (gbseq.findtext("GBSeq_organism") or "").strip()
        tax = (gbseq.findtext("GBSeq_taxonomy") or "").strip()
        if not acc or not org or "Coleoptera" not in tax:
            continue

        binom = normalize_clean_binomial(org)
        if binom is None:
            continue
        genus, species = binom
        lineage = _parse_taxonomy_lineage(tax, genus, species)
        if not lineage["family"]:
            continue

        country = ""
        lat_lon = ""
        for feat in gbseq.findall(".//GBFeature"):
            if feat.findtext("GBFeature_key") == "source":
                for q in feat.findall(".//GBQualifier"):
                    qname = q.findtext("GBQualifier_name") or ""
                    qval = q.findtext("GBQualifier_value") or ""
                    if qname in ("country", "geo_loc_name") and not country:
                        country = qval.split(":")[0].strip()
                    elif qname == "lat_lon" and not lat_lon:
                        lat_lon = qval.strip()

        cox1_seq, extraction_mode = _extract_cox1_from_gbseq(gbseq)
        if not cox1_seq:
            continue

        sliced = anchor_and_slice_folmer(cox1_seq, max_pad_5p=6, max_pad_3p=2)
        if sliced is None:
            continue
        if sliced.has_internal_stop or sliced.internal_ambiguous_count > 2:
            continue

        rows.append(
            {
                "accession": acc,
                "source_tier": source_tier,
                "extraction_mode": extraction_mode,
                "organism_raw": org,
                "family": lineage["family"],
                "subfamily": lineage["subfamily"],
                "tribe": lineage["tribe"],
                "genus": lineage["genus"],
                "species": lineage["species"],
                "country": country,
                "lat_lon": lat_lon,
                "aa_identity_template": sliced.aa_identity_to_template,
                "internal_ambig_bp": sliced.internal_ambiguous_count,
                "pad_5p": sliced.pad_5p,
                "pad_3p": sliced.pad_3p,
                "folmer_658": sliced.folmer_658,
                "bf3_br2_418": sliced.bf3_br2_418,
                "leray_313": sliced.leray_313,
            }
        )
    return rows


def harvest_uid_batches(
    ncbi_mod,
    uids: list[str],
    source_tier: str,
    batch_size: int = 100,
    checkpoint_parquet: Path | None = None,
) -> pd.DataFrame:
    """Fetches GenBank XML in batches via `ncbi_mod.efetch` and returns curated COI rows."""
    all_rows: list[dict[str, Any]] = []
    n_batches = (len(uids) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(uids), batch_size), start=1):
        batch = uids[start : start + batch_size]
        xml_text = ncbi_mod.efetch("nuccore", ",".join(batch), retmode="xml", rettype="gb")
        if xml_text:
            all_rows.extend(parse_gbxml_batch(xml_text, source_tier=source_tier))
        if b_idx % 10 == 0 or b_idx == n_batches:
            print(
                f"  [{source_tier}] Batch {b_idx}/{n_batches} ({min(start+batch_size, len(uids)):,}/{len(uids):,} UIDs) "
                f"-> {len(all_rows):,} verified Table-5 COI records retained.",
                flush=True,
            )
            if checkpoint_parquet is not None and all_rows:
                checkpoint_parquet.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(all_rows).to_parquet(checkpoint_parquet, index=False)

    df = pd.DataFrame(all_rows)
    if checkpoint_parquet is not None and len(df):
        checkpoint_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(checkpoint_parquet, index=False)
    return df
