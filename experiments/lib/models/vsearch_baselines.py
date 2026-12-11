"""Native C++ VSEARCH (v2.30.1 ARM64) ecological baselines: `VSEARCH + LCA` and `SINTAX`.

Wraps locally installed `/opt/homebrew/bin/vsearch` using standard SINTAX-formatted taxonomic
FASTA headers (`>acc;tax=f:Carabidae,g:Carabus,s:Carabus_granulatus;`) so ecological baselines
run reproducibly on 8 Apple M1 cores at full native speed.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import subprocess
import tempfile
import pandas as pd


RANK_IDENTITY_CUTOFFS = {
    "species": 97.0,
    "genus": 90.0,
    "subfamily": 85.0,
    "family": 80.0,
}


def _clean_tax_token(val: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", (val or "").strip())


def write_sintax_fasta(df: pd.DataFrame, seq_col: str, out_fa: Path) -> None:
    """Writes reference sequences in VSEARCH SINTAX header format."""
    with open(out_fa, "w", encoding="utf-8") as f:
        for row in df.itertuples():
            fam = _clean_tax_token(getattr(row, "family", ""))
            subf = _clean_tax_token(getattr(row, "subfamily", ""))
            gen = _clean_tax_token(getattr(row, "genus", ""))
            sp = _clean_tax_token(getattr(row, "species", ""))
            parts = []
            if fam:
                parts.append(f"f:{fam}")
            if subf:
                parts.append(f"sf:{subf}")
            if gen:
                parts.append(f"g:{gen}")
            if sp:
                parts.append(f"s:{sp}")
            tax_str = ",".join(parts)
            seq = getattr(row, seq_col)
            f.write(f">{row.accession};tax={tax_str};\n{seq}\n")


def run_vsearch_sintax(
    ref_df: pd.DataFrame,
    query_df: pd.DataFrame,
    ref_seq_col: str = "folmer_658",
    query_seq_col: str = "leray_313",
    cutoff: float = 0.80,
    threads: int = 8,
) -> pd.DataFrame:
    """Runs `vsearch --sintax` and parses predicted rank assignments & bootstrap confidences."""
    with tempfile.TemporaryDirectory(prefix="vsearch_sintax_") as tmp:
        tmpdir = Path(tmp)
        ref_fa = tmpdir / "ref.fa"
        qry_fa = tmpdir / "qry.fa"
        out_tsv = tmpdir / "sintax.tsv"

        write_sintax_fasta(ref_df, ref_seq_col, ref_fa)
        with open(qry_fa, "w", encoding="utf-8") as fq:
            for i, row in enumerate(query_df.itertuples()):
                fq.write(f">Q{i}|{row.accession}\n{getattr(row, query_seq_col)}\n")

        subprocess.run(
            [
                "vsearch",
                "--sintax",
                str(qry_fa),
                "--db",
                str(ref_fa),
                "--tabbedout",
                str(out_tsv),
                "--sintax_cutoff",
                str(cutoff),
                "--strand",
                "plus",
                "--threads",
                str(threads),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        parsed: dict[int, dict[str, object]] = {}
        with open(out_tsv, "r", encoding="utf-8") as fo:
            for line in fo:
                cols = line.rstrip("\n").split("\t")
                q_idx = int(cols[0].split("|")[0][1:])
                raw_full = cols[1] if len(cols) > 1 else ""
                accepted = cols[3] if len(cols) > 3 else ""
                rec: dict[str, object] = {
                    "family": "UNASSIGNED",
                    "subfamily": "UNASSIGNED",
                    "genus": "UNASSIGNED",
                    "species": "UNASSIGNED",
                    "family_conf": 0.0,
                    "subfamily_conf": 0.0,
                    "genus_conf": 0.0,
                    "species_conf": 0.0,
                }
                # Parse raw scores `f:Carabidae(1.00),g:Carabus(0.92),s:Carabus_granulatus(0.71)`
                for m in re.finditer(r"(f|sf|g|s):([^(,]+)\(([0-9.]+)\)", raw_full):
                    code, name, conf = m.group(1), m.group(2).replace("_", " "), float(m.group(3))
                    rank_map = {"f": "family", "sf": "subfamily", "g": "genus", "s": "species"}
                    rname = rank_map[code]
                    rec[f"{rname}_conf"] = conf
                    if cutoff <= 0.001:
                        rec[rname] = name
                if cutoff > 0.001:
                    for m in re.finditer(r"(f|sf|g|s):([^,]+)", accepted):
                        code, name = m.group(1), m.group(2).replace("_", " ")
                        rank_map = {"f": "family", "sf": "subfamily", "g": "genus", "s": "species"}
                        rec[rank_map[code]] = name
                parsed[q_idx] = rec

        rows = [
            parsed.get(
                i,
                {
                    "family": "UNASSIGNED",
                    "subfamily": "UNASSIGNED",
                    "genus": "UNASSIGNED",
                    "species": "UNASSIGNED",
                    "family_conf": 0.0,
                    "subfamily_conf": 0.0,
                    "genus_conf": 0.0,
                    "species_conf": 0.0,
                },
            )
            for i in range(len(query_df))
        ]
        return pd.DataFrame(rows)


def run_vsearch_lca(
    ref_df: pd.DataFrame,
    query_df: pd.DataFrame,
    ref_seq_col: str = "folmer_658",
    query_seq_col: str = "leray_313",
    top_pct_margin: float = 1.0,
    use_fixed_cutoffs: bool = True,
    threads: int = 8,
) -> pd.DataFrame:
    """Runs `vsearch --usearch_global` + rank-specific identity cutoffs + top-margin LCA consensus."""
    ref_meta = ref_df.set_index("accession")[["family", "subfamily", "genus", "species"]].to_dict("index")

    with tempfile.TemporaryDirectory(prefix="vsearch_lca_") as tmp:
        tmpdir = Path(tmp)
        ref_fa = tmpdir / "ref.fa"
        qry_fa = tmpdir / "qry.fa"
        out_b6 = tmpdir / "hits.b6"

        with open(ref_fa, "w", encoding="utf-8") as fr:
            for row in ref_df.itertuples():
                fr.write(f">{row.accession}\n{getattr(row, ref_seq_col)}\n")
        with open(qry_fa, "w", encoding="utf-8") as fq:
            for i, row in enumerate(query_df.itertuples()):
                fq.write(f">Q{i}\n{getattr(row, query_seq_col)}\n")

        subprocess.run(
            [
                "vsearch",
                "--usearch_global",
                str(qry_fa),
                "--db",
                str(ref_fa),
                "--id",
                "0.75" if use_fixed_cutoffs else "0.65",
                "--maxaccepts",
                "25",
                "--maxrejects",
                "64",
                "--strand",
                "plus",
                "--blast6out",
                str(out_b6),
                "--threads",
                str(threads),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        hits_by_q: dict[int, list[tuple[str, float]]] = {}
        if out_b6.exists():
            with open(out_b6, "r", encoding="utf-8") as fb:
                for line in fb:
                    cols = line.rstrip("\n").split("\t")
                    qi = int(cols[0][1:])
                    tacc = cols[1]
                    pident = float(cols[2])
                    hits_by_q.setdefault(qi, []).append((tacc, pident))

        results = []
        for i in range(len(query_df)):
            qhits = hits_by_q.get(i, [])
            rec = {r: "UNASSIGNED" for r in ("family", "subfamily", "genus", "species")}
            rec["top_pident"] = 0.0
            if qhits:
                best_acc, best_id = max(qhits, key=lambda h: h[1])
                rec["top_pident"] = best_id
                if use_fixed_cutoffs:
                    window = [h[0] for h in qhits if h[1] >= (best_id - top_pct_margin)]
                    for rank, min_id in RANK_IDENTITY_CUTOFFS.items():
                        if best_id >= min_id:
                            vals = [ref_meta[a][rank] for a in window if a in ref_meta and ref_meta[a][rank]]
                            if vals:
                                top_val, cnt = Counter(vals).most_common(1)[0]
                                if cnt == len(vals):
                                    rec[rank] = top_val
                else:
                    for rank in RANK_IDENTITY_CUTOFFS:
                        rec[rank] = ref_meta[best_acc][rank] if best_acc in ref_meta else "UNASSIGNED"
            results.append(rec)
        return pd.DataFrame(results)
