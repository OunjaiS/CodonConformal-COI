"""Streaming, low-disk (< 800 MB peak) Nuclear NUMT miner across all NCBI RefSeq Coleoptera Assemblies.

Uses the official `ncbi-sequence-fetch` wrapper (`ncbi_fetch.py`) for NCBI Assembly discovery and streams
one RefSeq Coleoptera genome assembly (`.fna.gz`) at a time:
  1. Excludes mitochondrial/plastid records AND requires large nuclear chromosomes/scaffolds (>= 100 kb)
     so unplaced free mitochondrial contigs (~15-25 kb) can NEVER contaminate the nuclear set.
  2. Runs local `blastn` (`-task blastn -word_size 7 -evalue 1e-10`) against our full Coleoptera mitogenome
     Folmer-658 COI reference database, capturing both young cryptic NUMTs (up to 99.5% identity) and
     older divergent NUMTs (down to 65.0% identity, length >= 250 bp).
  3. Checkpoints incrementally after each species and immediately deletes temporary genome & BLAST files.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import urllib.request

import dotenv
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.lib.data.amplicon_slicer import translate_table5_safe  # noqa: E402

NCBI_SKILL_SCRIPT = Path(
    "/Users/sarawut/.gemini/config/plugins/structural-biology/skills/ncbi_sequence_fetch/scripts/ncbi_fetch.py"
)


def _load_ncbi_skill_module():
    dotenv.load_dotenv(Path.home() / ".env")
    dotenv.load_dotenv()
    spec = importlib.util.spec_from_file_location("ncbi_fetch_skill", NCBI_SKILL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def list_refseq_coleoptera_assemblies(max_assemblies: int = 50) -> list[dict[str, str]]:
    """Queries NCBI `assembly` via the official `ncbi_fetch` skill wrapper for RefSeq Coleoptera genomes."""
    ncbi_mod = _load_ncbi_skill_module()
    uids, _ = ncbi_mod.esearch("assembly", "Coleoptera[Organism] AND latest_refseq[Filter]", retmax=max_assemblies)
    if not uids:
        return []

    sum_text = ncbi_mod._eutils_get(
        "esummary.fcgi",
        {"db": "assembly", "id": ",".join(uids), "retmode": "json"},
    )
    if not sum_text:
        return []
    docset = json.loads(sum_text).get("result", {})
    assemblies: list[dict[str, str]] = []
    for uid in uids:
        rec = docset.get(uid, {})
        ftp_path = rec.get("ftppath_refseq", "")
        if not ftp_path:
            continue
        https_base = ftp_path.replace("ftp://", "https://")
        asm_label = https_base.rstrip("/").split("/")[-1]
        fna_url = f"{https_base}/{asm_label}_genomic.fna.gz"
        assemblies.append(
            {
                "uid": uid,
                "accession": rec.get("assemblyaccession", ""),
                "species": rec.get("speciesname", ""),
                "organism": rec.get("organism", ""),
                "assembly_level": rec.get("assemblystatus", ""),
                "fna_url": fna_url,
            }
        )
    return assemblies


def _filter_nuclear_scaffolds(gz_path: Path, nuclear_fa: Path, min_scaffold_bp: int = 100_000) -> tuple[int, int]:
    """Writes only large genuine nuclear chromosomes/scaffolds (>= 100 kb, non-mitochondrial) to `nuclear_fa`."""
    kept_scaffolds = 0
    kept_bp = 0
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fin, open(nuclear_fa, "w", encoding="utf-8") as fout:
        header = ""
        chunks: list[str] = []

        def flush() -> None:
            nonlocal kept_scaffolds, kept_bp
            if not header:
                return
            low = header.lower()
            if "mitochondr" in low or "plastid" in low or "non-nuclear" in low:
                return
            seq = "".join(chunks)
            if len(seq) >= min_scaffold_bp:
                fout.write(f"{header}\n{seq}\n")
                kept_scaffolds += 1
                kept_bp += len(seq)

        for line in fin:
            if line.startswith(">"):
                flush()
                header = line.strip()
                chunks = []
            else:
                chunks.append(line.strip().upper())
        flush()
    return kept_scaffolds, kept_bp


def mine_numts_from_assemblies(
    coi_reference_parquet: Path,
    out_parquet: Path,
    max_assemblies: int = 30,
    min_len_bp: int = 250,
    min_pident: float = 65.0,
    max_pident: float = 99.5,
) -> pd.DataFrame:
    """Streams RefSeq Coleoptera genomes and extracts authentic nuclear NUMTs with incremental checkpointing."""
    ref_df = pd.read_parquet(coi_reference_parquet)
    assemblies = list_refseq_coleoptera_assemblies(max_assemblies=max_assemblies)
    target_asms = assemblies[:max_assemblies]
    print(f"[NUMT Miner] Found {len(assemblies)} RefSeq Coleoptera nuclear assemblies; processing {len(target_asms)}...")

    existing_rows: list[dict[str, Any]] = []
    done_accessions: set[str] = set()
    checkpoint_json = out_parquet.with_suffix(".checkpoint.json")
    if checkpoint_json.exists():
        ckpt = json.loads(checkpoint_json.read_text(encoding="utf-8"))
        existing_rows = ckpt.get("rows", [])
        done_accessions = set(ckpt.get("done_accessions", []))
        print(f"  Resuming from checkpoint: {len(done_accessions)} assemblies already processed ({len(existing_rows)} NUMTs).")

    numt_rows = list(existing_rows)

    with tempfile.TemporaryDirectory(prefix="coleoptera_numt_") as tmp_str:
        tmpdir = Path(tmp_str)
        query_fa = tmpdir / "coi_folmer_queries.fa"
        # Build representative COI query panel (1 per genus + all RefSeq mitogenome species, max ~600 queries for fast BLAST)
        mt_tier = ref_df[ref_df["source_tier"].astype(str).str.contains("mitogenome", na=False)]
        other_tier = ref_df.drop_duplicates(subset=["genus"]).head(300)
        q_panel = pd.concat([mt_tier, other_tier], ignore_index=True).drop_duplicates(subset=["species"])
        with open(query_fa, "w", encoding="utf-8") as fq:
            for row in q_panel.itertuples():
                fq.write(f">{row.accession}|{row.species.replace(' ', '_')}\n{row.folmer_658}\n")
        print(f"  Built COI BLAST query panel with {len(q_panel)} diverse mitogenome/genus representatives.")

        for idx, asm in enumerate(target_asms, start=1):
            sp = asm["species"]
            acc = asm["accession"]
            if acc in done_accessions:
                continue

            gz_file = tmpdir / f"{acc}.fna.gz"
            nuc_fa = tmpdir / f"{acc}_nuclear.fa"
            db_prefix = tmpdir / f"{acc}_db"
            blast_tsv = tmpdir / f"{acc}_hits.tsv"

            print(f"  [{idx}/{len(target_asms)}] Streaming {sp} ({acc}, {asm['assembly_level']})...", flush=True)
            try:
                subprocess.run(
                    ["curl", "-sSL", "--retry", "3", "--max-time", "180", "-o", str(gz_file), asm["fna_url"]],
                    check=True,
                )
                n_scaf, n_bp = _filter_nuclear_scaffolds(gz_file, nuc_fa, min_scaffold_bp=100_000)
                gz_file.unlink(missing_ok=True)
                if n_scaf == 0:
                    done_accessions.add(acc)
                    continue

                subprocess.run(
                    ["makeblastdb", "-in", str(nuc_fa), "-dbtype", "nucl", "-out", str(db_prefix)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    [
                        "blastn",
                        "-task",
                        "blastn",
                        "-word_size",
                        "9",
                        "-query",
                        str(query_fa),
                        "-db",
                        str(db_prefix),
                        "-evalue",
                        "1e-12",
                        "-max_target_seqs",
                        "250",
                        "-num_threads",
                        "8",
                        "-outfmt",
                        "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore sseq",
                        "-out",
                        str(blast_tsv),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

                raw_hits: list[dict[str, Any]] = []
                if blast_tsv.exists():
                    with open(blast_tsv, "r", encoding="utf-8") as fb:
                        for line in fb:
                            cols = line.rstrip("\n").split("\t")
                            if len(cols) < 13:
                                continue
                            pident = float(cols[2])
                            alen = int(cols[3])
                            gapopen = int(cols[5])
                            qstart, qend = int(cols[6]), int(cols[7])
                            sstart, send = int(cols[8]), int(cols[9])
                            bitscore = float(cols[11])
                            sseq_aligned = cols[12].upper()
                            ungapped_seq = "".join(c for c in sseq_aligned if c in "ACGTN")
                            if alen < min_len_bp or len(ungapped_seq) < min_len_bp:
                                continue
                            if not (min_pident <= pident <= max_pident):
                                continue
                            if ungapped_seq.count("N") / len(ungapped_seq) > 0.02:
                                continue
                            lo, hi = min(sstart, send), max(sstart, send)
                            strand = "+" if sstart <= send else "-"
                            raw_hits.append(
                                {
                                    "sseqid": cols[1],
                                    "strand": strand,
                                    "lo": lo,
                                    "hi": hi,
                                    "pident": pident,
                                    "alen": alen,
                                    "gapopen": gapopen,
                                    "qstart": min(qstart, qend),
                                    "qend": max(qstart, qend),
                                    "bitscore": bitscore,
                                    "qseqid": cols[0],
                                    "sseq_aligned": sseq_aligned,
                                    "sequence": ungapped_seq,
                                }
                            )

                raw_hits.sort(key=lambda h: h["bitscore"], reverse=True)
                kept_loci: list[dict[str, Any]] = []
                for h in raw_hits:
                    overlaps = any(
                        k["sseqid"] == h["sseqid"] and not (h["hi"] < k["lo"] or h["lo"] > k["hi"])
                        for k in kept_loci
                    )
                    if not overlaps:
                        kept_loci.append(h)

                for locus_idx, h in enumerate(kept_loci, start=1):
                    seq = h["sequence"]
                    # Exact reading frame implied by Folmer coordinate `qstart` (1-based):
                    # In Folmer 1..658, codon 1 starts at 1-based position 2 (`(pos - 2) % 3 == 0`).
                    expected_frame = (3 - ((h["qstart"] - 2) % 3)) % 3
                    _, expected_frame_stops = translate_table5_safe(seq, frame=expected_frame)
                    min_stops_any_frame = min(translate_table5_safe(seq, frame=f)[1] for f in (0, 1, 2))
                    indel_count = h["sseq_aligned"].count("-")
                    has_frameshift = (h["gapopen"] > 0) and (indel_count % 3 != 0)
                    category = (
                        "cryptic_numt"
                        if (expected_frame_stops == 0 and min_stops_any_frame == 0 and not has_frameshift)
                        else "obvious_numt"
                    )
                    numt_rows.append(
                        {
                            "numt_id": f"{acc}_NUMT_{locus_idx:03d}",
                            "host_assembly": acc,
                            "host_species": sp,
                            "assembly_level": asm["assembly_level"],
                            "scaffold_id": h["sseqid"],
                            "scaffold_start": h["lo"],
                            "scaffold_end": h["hi"],
                            "strand": h["strand"],
                            "best_mt_match": h["qseqid"],
                            "folmer_qstart": h["qstart"],
                            "folmer_qend": h["qend"],
                            "length_bp": len(seq),
                            "pct_identity_mt": h["pident"],
                            "gapopen": h["gapopen"],
                            "expected_frame_stops_table5": expected_frame_stops,
                            "min_internal_stops_table5": min_stops_any_frame,
                            "has_frameshift": has_frameshift,
                            "covers_leray_window": (h["qstart"] <= 370 and h["qend"] >= 635),
                            "covers_bf3_window": (h["qstart"] <= 265 and h["qend"] >= 635),
                            "numt_category": category,
                            "sequence": seq,
                        }
                    )
                done_accessions.add(acc)
                out_parquet.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_json.write_text(
                    json.dumps({"done_accessions": sorted(done_accessions), "rows": numt_rows}),
                    encoding="utf-8",
                )
                sp_rows = [r for r in numt_rows if r["host_assembly"] == acc]
                n_cryp = sum(1 for r in sp_rows if r["numt_category"] == "cryptic_numt")
                print(
                    f"      -> {len(sp_rows)} nuclear NUMTs ({n_cryp} cryptic in-frame, {len(sp_rows)-n_cryp} obvious) "
                    f"across {n_scaf} scaffolds >=100kb ({n_bp/1e6:.1f} Mb).",
                    flush=True,
                )
            except Exception as exc:
                print(f"      [WARN] Skipping {acc} ({sp}) due to error: {exc}", flush=True)
            finally:
                for p in tmpdir.glob(f"{acc}*"):
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink(missing_ok=True)

    df_numts = pd.DataFrame(numt_rows)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_numts.to_parquet(out_parquet, index=False)
    print(
        f"[NUMT Miner] Complete! Saved {len(df_numts)} authentic nuclear NUMTs "
        f"({(df_numts['numt_category'] == 'cryptic_numt').sum() if len(df_numts) else 0} cryptic in-frame) -> {out_parquet}"
    )
    return df_numts


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-mine authentic nuclear NUMTs from RefSeq Coleoptera genomes")
    parser.add_argument("--coi-reference", type=Path, required=True)
    parser.add_argument("--max-assemblies", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mine_numts_from_assemblies(args.coi_reference, args.output, max_assemblies=args.max_assemblies)


if __name__ == "__main__":
    main()
