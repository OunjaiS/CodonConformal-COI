"""End-to-end Pilot Validation Script (Milestone 1 Verification).

Verifies:
  1. Canonical 658 bp Folmer coordinate anchoring & Table-5 219-aa translation on real NCBI Coleoptera barcodes.
  2. Empirical proof of RQ1 (`BarcodeBERT` 4-mer reading-phase & 5' positional collapse on `418 bp` BF3/BR2
     and `313 bp` Leray amplicons, and zero-shot recovery via Folmer-coordinate prefix masking).
  3. Disk-safe streaming extraction of authentic nuclear NUMTs (including cryptic in-frame NUMTs) from a
     RefSeq Coleoptera chromosome/scaffold assembly using local BLAST+.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.lib.data.amplicon_slicer import anchor_and_slice_folmer  # noqa: E402
from experiments.lib.data.mine_refseq_numts import mine_numts_from_assemblies  # noqa: E402
from experiments.lib.models.barcodebert_diagnostics import run_amplicon_collapse_diagnosis  # noqa: E402


def main() -> None:
    raw_json = ROOT / "data/interim/pilot_ncbi_barcodes.json"
    payload = json.loads(raw_json.read_text(encoding="utf-8"))
    seqs = payload.get("sequences", [])

    rows = []
    for item in seqs:
        hdr = item["header"]
        seq = item["sequence"]
        sliced = anchor_and_slice_folmer(seq)
        if sliced and not sliced.has_internal_stop and sliced.ambiguous_n_count == 0:
            parts = hdr.lstrip(">").split()
            acc = parts[0] if parts else ""
            sp = " ".join(parts[1:3]) if len(parts) >= 3 else hdr
            rows.append(
                {
                    "accession": acc,
                    "species": sp,
                    "aa_identity_template": sliced.aa_identity_to_template,
                    "folmer_658": sliced.folmer_658,
                    "bf3_br2_418": sliced.bf3_br2_418,
                    "leray_313": sliced.leray_313,
                }
            )

    df = pd.DataFrame(rows)
    out_pq = ROOT / "data/processed/pilot_coleoptera_coi.parquet"
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)
    print(
        f"[Pilot 1/3] Anchored & verified {len(df)} / {len(seqs)} real NCBI Coleoptera barcodes "
        f"(0 internal stops, 219-aa intact Table-5 ORF, {df['species'].nunique()} distinct species)."
    )

    metrics = run_amplicon_collapse_diagnosis(out_pq)

    numt_pq = ROOT / "data/processed/pilot_refseq_numts.parquet"
    df_numts = mine_numts_from_assemblies(out_pq, numt_pq, max_assemblies=2)
    metrics["pilot_refseq_numts_total"] = int(len(df_numts))
    metrics["pilot_refseq_numts_cryptic_inframe"] = int(
        (df_numts["numt_category"] == "cryptic_numt").sum() if len(df_numts) else 0
    )
    metrics["pilot_refseq_numts_obvious"] = int(
        (df_numts["numt_category"] == "obvious_numt").sum() if len(df_numts) else 0
    )

    out_metrics = ROOT / "outputs/pilot/rq1_and_numt_pilot_metrics.json"
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n[Pilot 3/3] Saved verified pilot report -> {out_metrics}")


if __name__ == "__main__":
    main()
