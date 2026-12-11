"""Expands Tier-3 Authentic Nuclear NUMT dataset with 25 diverse Chromosome-Level GenBank/DToL Beetle Genomes.

Selects compact (< 600 Mb), chromosome-level Coleoptera assemblies across diverse families not yet represented
in the 27 RefSeq assemblies, streams one `.fna.gz` at a time (`scaffolds >= 100 kb`, non-mitochondrial),
extracts authentic nuclear NUMTs (`cryptic_numt` vs `obvious_numt`), deletes temporary genome files immediately,
and merges with the 27 RefSeq assemblies into `coleoptera_52genomes_nuclear_numts_v3.parquet`.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.lib.data.amplicon_slicer import translate_table5_safe  # noqa: E402
from experiments.lib.data.mine_refseq_numts import _filter_nuclear_scaffolds, _load_ncbi_skill_module  # noqa: E402


def discover_diverse_chromosome_assemblies(existing_species: set[str], target_new: int = 25) -> list[dict[str, str]]:
    ncbi_mod = _load_ncbi_skill_module()
    uids, total = ncbi_mod.esearch(
        "assembly",
        'Coleoptera[Organism] AND "chromosome"[Assembly Level] AND latest_genbank[Filter]',
        retmax=320,
    )
    print(f"[Genome Discovery] Found {total} chromosome-level GenBank Coleoptera assemblies; inspecting top {len(uids)}...", flush=True)
    candidates: list[dict[str, str]] = []
    seen_sp = set(existing_species)
    seen_genera: dict[str, int] = {}

    for i in range(0, len(uids), 45):
        batch = uids[i : i + 45]
        txt = ncbi_mod._eutils_get("esummary.fcgi", {"db": "assembly", "id": ",".join(batch), "retmode": "json"})
        if not txt:
            continue
        res = json.loads(txt).get("result", {})
        for uid in batch:
            rec = res.get(uid, {})
            sp = (rec.get("speciesname") or "").strip()
            ftp = (rec.get("ftppath_genbank") or "").strip()
            if not sp or not ftp or sp in seen_sp or len(sp.split()) < 2:
                continue
            genus = sp.split()[0]
            # Limit to at most 1 species per genus so we maximize phylogenetic breadth across Coleoptera!
            if seen_genera.get(genus, 0) >= 1:
                continue
            https_base = ftp.replace("ftp://", "https://")
            asm_label = https_base.rstrip("/").split("/")[-1]
            fna_url = f"{https_base}/{asm_label}_genomic.fna.gz"
            candidates.append(
                {
                    "uid": uid,
                    "accession": rec.get("assemblyaccession", ""),
                    "species": sp,
                    "assembly_level": rec.get("assemblystatus", "Chromosome"),
                    "fna_url": fna_url,
                }
            )
            seen_sp.add(sp)
            seen_genera[genus] = 1
            if len(candidates) >= target_new + 35:
                break
        if len(candidates) >= target_new + 35:
            break

    # Filter via HTTP HEAD Content-Length <= 220 MB compressed (~650 Mb genome) for fast, low-temp-disk streaming
    selected: list[dict[str, str]] = []
    for c in candidates:
        try:
            req = urllib.request.Request(c["fna_url"], method="HEAD")
            with urllib.request.urlopen(req, timeout=8) as resp:
                clen = int(resp.headers.get("Content-Length", "0"))
            if 5_000_000 <= clen <= 220_000_000:
                c["gz_mb"] = round(clen / 1e6, 1)
                selected.append(c)
                if len(selected) >= target_new:
                    break
        except Exception:
            continue
    print(f"[Genome Discovery] Selected {len(selected)} compact chromosome-level genomes across {len(selected)} distinct genera!", flush=True)
    return selected


def main() -> None:
    ref_coi = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    old_numts = pd.read_parquet(ROOT / "data/processed/coleoptera_refseq_nuclear_numts_v1.parquet")

    # Get already-scanned RefSeq species from previous 27-assembly run
    ckpt_old = json.loads((ROOT / "data/processed/coleoptera_refseq_nuclear_numts_v1.checkpoint.json").read_text())
    existing_sp = set(old_numts["host_species"].unique())

    new_asms = discover_diverse_chromosome_assemblies(existing_sp, target_new=25)
    out_pq = ROOT / "data/processed/coleoptera_expanded_nuclear_numts_v3.parquet"
    ckpt_v3 = out_pq.with_suffix(".checkpoint.json")

    rows: list[dict[str, Any]] = old_numts.to_dict("records")
    done_acc: set[str] = set(ckpt_old.get("done_accessions", []))
    if ckpt_v3.exists():
        c3 = json.loads(ckpt_v3.read_text())
        rows = c3["rows"]
        done_acc = set(c3["done_accessions"])

    with tempfile.TemporaryDirectory(prefix="coleoptera_numt_v3_") as tmp_str:
        tmpdir = Path(tmp_str)
        query_fa = tmpdir / "coi_queries.fa"
        base_panel = ref_coi.sort_values("is_mitogenome", ascending=False).drop_duplicates(subset=["family"])

        for idx, asm in enumerate(new_asms, start=1):
            acc = asm["accession"]
            sp = asm["species"]
            if acc in done_acc:
                continue
            host_genus = sp.split()[0]
            genus_matches = ref_coi[ref_coi["genus"] == host_genus].head(5)
            q_panel = pd.concat([genus_matches, base_panel], ignore_index=True).drop_duplicates(subset=["species"])
            with open(query_fa, "w", encoding="utf-8") as fq:
                for r in q_panel.itertuples():
                    fq.write(f">{r.accession}|{r.species.replace(' ', '_')}\n{r.folmer_658}\n")

            gz_file = tmpdir / f"{acc}.fna.gz"
            nuc_fa = tmpdir / f"{acc}_nuc.fa"
            db_pfx = tmpdir / f"{acc}_db"
            hits_tsv = tmpdir / f"{acc}_hits.tsv"
            print(f"  [{idx}/{len(new_asms)}] Streaming {sp} ({acc}, {asm['gz_mb']} MB gz)...", flush=True)
            try:
                urllib.request.urlretrieve(asm["fna_url"], gz_file)
                n_scaf, n_bp = _filter_nuclear_scaffolds(gz_file, nuc_fa, min_scaffold_bp=100_000)
                gz_file.unlink(missing_ok=True)
                if n_scaf == 0:
                    done_acc.add(acc)
                    continue
                subprocess.run(["makeblastdb", "-in", str(nuc_fa), "-dbtype", "nucl", "-out", str(db_pfx)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(
                    [
                        "blastn", "-task", "blastn", "-word_size", "11", "-query", str(query_fa), "-db", str(db_pfx),
                        "-evalue", "1e-12", "-max_target_seqs", "250", "-num_threads", "8",
                        "-outfmt", "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore sseq",
                        "-out", str(hits_tsv),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                raw_hits = []
                if hits_tsv.exists():
                    for line in hits_tsv.read_text().splitlines():
                        cols = line.split("\t")
                        if len(cols) < 13:
                            continue
                        pident, alen, gapopen = float(cols[2]), int(cols[3]), int(cols[5])
                        qstart, qend = int(cols[6]), int(cols[7])
                        sstart, send = int(cols[8]), int(cols[9])
                        bitscore = float(cols[11])
                        sseq_aln = cols[12].upper()
                        ungapped = "".join(c for c in sseq_aln if c in "ACGTN")
                        if alen < 250 or len(ungapped) < 250 or not (65.0 <= pident <= 99.5):
                            continue
                        if ungapped.count("N") / len(ungapped) > 0.02:
                            continue
                        raw_hits.append({
                            "sseqid": cols[1], "strand": "+" if sstart <= send else "-",
                            "lo": min(sstart, send), "hi": max(sstart, send), "pident": pident,
                            "alen": alen, "gapopen": gapopen, "qstart": min(qstart, qend), "qend": max(qstart, qend),
                            "bitscore": bitscore, "qseqid": cols[0], "sseq_aligned": sseq_aln, "sequence": ungapped,
                        })
                raw_hits.sort(key=lambda h: h["bitscore"], reverse=True)
                kept = []
                for h in raw_hits:
                    if not any(k["sseqid"] == h["sseqid"] and not (h["hi"] < k["lo"] or h["lo"] > k["hi"]) for k in kept):
                        kept.append(h)
                for l_idx, h in enumerate(kept, start=1):
                    seq = h["sequence"]
                    exp_frame = (3 - ((h["qstart"] - 2) % 3)) % 3
                    _, exp_stops = translate_table5_safe(seq, frame=exp_frame)
                    min_stops = min(translate_table5_safe(seq, frame=f)[1] for f in (0, 1, 2))
                    has_fs = (h["gapopen"] > 0) and (h["sseq_aligned"].count("-") % 3 != 0)
                    cat = "cryptic_numt" if (exp_stops == 0 and min_stops == 0 and not has_fs) else "obvious_numt"
                    rows.append({
                        "numt_id": f"{acc}_NUMT_{l_idx:03d}", "host_assembly": acc, "host_species": sp,
                        "assembly_level": asm["assembly_level"], "scaffold_id": h["sseqid"],
                        "scaffold_start": h["lo"], "scaffold_end": h["hi"], "strand": h["strand"],
                        "best_mt_match": h["qseqid"], "folmer_qstart": h["qstart"], "folmer_qend": h["qend"],
                        "length_bp": len(seq), "pct_identity_mt": h["pident"], "gapopen": h["gapopen"],
                        "expected_frame_stops_table5": exp_stops, "min_internal_stops_table5": min_stops,
                        "has_frameshift": has_fs, "covers_leray_window": (h["qstart"] <= 370 and h["qend"] >= 635),
                        "covers_bf3_window": (h["qstart"] <= 265 and h["qend"] >= 635),
                        "numt_category": cat, "sequence": seq,
                    })
                done_acc.add(acc)
                ckpt_v3.write_text(json.dumps({"done_accessions": sorted(done_acc), "rows": rows}))
                sp_r = [r for r in rows if r["host_assembly"] == acc]
                nc = sum(1 for r in sp_r if r["numt_category"] == "cryptic_numt")
                print(f"      -> {len(sp_r)} NUMTs ({nc} cryptic, {len(sp_r)-nc} obvious) across {n_scaf} chromosomes/scaffolds ({n_bp/1e6:.1f} Mb)", flush=True)
            except Exception as exc:
                print(f"      [WARN] Skipped {acc}: {exc}", flush=True)
            finally:
                for p in tmpdir.glob(f"{acc}*"):
                    shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

    df_out = pd.DataFrame(rows)
    df_out.to_parquet(out_pq, index=False)
    print(
        f"\n[Expanded NUMTs Complete] Total Genomes Scanned={len(done_acc)} | "
        f"Total NUMTs={len(df_out)} | Cryptic In-Frame={(df_out['numt_category']=='cryptic_numt').sum()} | "
        f"Host Species with NUMTs={df_out['host_species'].nunique()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
