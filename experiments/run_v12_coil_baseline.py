"""Protocol C/D baseline: the coil profile-HMM COI-5P filter (Nugent et al., 2020) on the same sequences.

coil frames each read against a nucleotide profile HMM of COI-5P, translates it (here with the invertebrate
mitochondrial code, trans_table = 5) and scores the translation against an amino-acid profile HMM. It flags a
read as `stop_codons` or `indel_likely` (amino-acid profile score below a fixed threshold). We run coil 1.2.4
(CRAN archive; R library in .rlib/) on the sequences of Protocol C and D and report:
  1. coil flags with default framing and with triple_translate = TRUE (all three forward frames tried),
  2. a calibrated coil score: the amino-acid profile score thresholded at the same 96.2% calibration
     quantile as our gate, fitted per window on the 1,807 calibration haplotypes (lower score = flagged),
  3. for each: cryptic-NUMT recall (all, without Harmonia axyridis, hosts whose own NCBI mtDNA the rule
     retains), retention of the 2,330 unseen mitochondrial haplotypes, and rejection of Coccinellidae.
coil accepts only a/c/g/t/n, so other IUPAC codes are written as n. coil scores are cached in
outputs/runs/v12_coil_scores.tsv; delete it to recompute (about 1 h on 8 cores).
Output: outputs/tables/V12_coil_Baseline.json
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_v9_numt_lineage_audit import HARMONIA, LADYBIRDS, WINDOWS, window_slice  # noqa: E402
from run_v10_numt_own_species_control import own_species_haplotypes  # noqa: E402

from codonconformal_coi.gate import has_stop_or_frameshift  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
CACHE = ROOT / "outputs/runs/v12_coil_scores.tsv"
QUANTILE = 0.962
R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
.libPaths(c(file.path(args[3], ".rlib"), .libPaths()))
suppressMessages({library(coil); library(parallel)})
d <- read.delim(args[1], header = TRUE, stringsAsFactors = FALSE)
one <- function(i) {
  a <- coi5p_pipe(d$seq[i], trans_table = 5)
  b <- coi5p_pipe(d$seq[i], trans_table = 5, triple_translate = TRUE)
  data.frame(key = d$key[i], aa_score = a$aaScore, indel = a$indel_likely, stops = a$stop_codons,
             aa_score_tt = b$aaScore, indel_tt = b$indel_likely, stops_tt = b$stop_codons)
}
r <- do.call(rbind, mclapply(seq_len(nrow(d)), one, mc.cores = 8))
r <- r[order(r$key), ]
write.table(r, args[2], sep = "\t", row.names = FALSE, quote = FALSE)
cat("coil", as.character(packageVersion("coil")), "scored", nrow(r), "sequences\n")
"""


def coil_ready(seq: str) -> str:
    return re.sub("[^ACGTN]", "N", seq.upper())


def build_inputs() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    numts = pd.read_parquet(ROOT / "data/processed/coleoptera_52genomes_clean_unique_numts_v3.parquet")
    wet = pd.read_parquet(ROOT / "data/processed/coleoptera_wetlab_external_validation_v4.parquet")
    own = own_species_haplotypes()
    cal = df[df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])]
    tst = df[df["split_global"].isin(["test_unseen_species", "test_unseen_genus"])]
    rows = []
    for col, min_len in WINDOWS.items():
        rows += [{"set": "calib_mt", "window": col, "id": a, "group": f, "seq": s}
                 for a, f, s in zip(cal["accession"], cal["family"], cal[col], strict=True)]
        rows += [{"set": "test_mt", "window": col, "id": a, "group": f, "seq": s}
                 for a, f, s in zip(tst["accession"], tst["family"], tst[col], strict=True)]
        rows += [{"set": "own_mt", "window": col, "id": a, "group": h, "seq": s}
                 for a, h, s in zip(own["accession"], own["host"], own[col], strict=True)]
        seg = numts["sequence"].map(lambda s, c=col: window_slice(s, c))
        keep = (seg.str.len() >= min_len) & ~seg.map(has_stop_or_frameshift)
        rows += [{"set": "cryptic_numt", "window": col, "id": i, "group": h, "seq": s}
                 for i, h, s in zip(numts.loc[keep, "numt_id"], numts.loc[keep, "host_species"], seg[keep], strict=True)]
    rows += [{"set": t, "window": "native", "id": a, "group": f, "seq": s}
             for t, a, f, s in zip(wet["record_type"], wet["accession"], wet["family"], wet["sequence"], strict=True)]
    out = pd.DataFrame(rows)
    out["seq"] = out["seq"].map(coil_ready)
    out["key"] = [f"k{i:06d}" for i in range(len(out))]
    return out


def run_coil(inp: pd.DataFrame) -> pd.DataFrame:
    if not CACHE.exists():
        tmp_in = CACHE.with_suffix(".input.tsv")
        r_file = CACHE.with_suffix(".R")
        inp[["key", "seq"]].to_csv(tmp_in, sep="\t", index=False)
        r_file.write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(r_file), str(tmp_in), str(CACHE), str(ROOT)], check=True)
        tmp_in.unlink()
        r_file.unlink()
    return inp.merge(pd.read_csv(CACHE, sep="\t"), on="key", validate="one_to_one")


def summarise(d: pd.DataFrame, flag: pd.Series) -> dict:
    """Recall and retention for one rule (``flag`` aligned with ``d``)."""
    d = d.assign(flag=flag.to_numpy())
    mt = d[d["set"] == "test_mt"]
    cr = d[d["set"] == "cryptic_numt"]
    own = d[d["set"] == "own_mt"]
    host_rej = own.groupby("group")["flag"].mean()
    retained = set(host_rej[host_rej == 0].index)
    lady = mt["group"] == LADYBIRDS
    sub = cr[cr["group"].isin(retained)]
    return {
        "cryptic_recall": round(float(cr["flag"].mean()), 4),
        "cryptic_recall_excl_harmonia": round(float(cr.loc[cr["group"] != HARMONIA, "flag"].mean()), 4),
        "cryptic_recall_own_mt_retained_hosts": round(float(sub["flag"].mean()), 4) if len(sub) else None,
        "n_loci_own_mt_retained_hosts": int(len(sub)),
        "n_hosts_own_mt_retained": int(sub["group"].nunique()),
        "mt_retention": round(float(1 - mt["flag"].mean()), 4),
        "mt_coccinellidae_rejection": round(float(mt.loc[lady, "flag"].mean()), 4),
        "mt_other_rejection": round(float(mt.loc[~lady, "flag"].mean()), 4),
    }


def main() -> None:
    d = run_coil(build_inputs())
    out: dict = {"coil_version": "1.2.4", "trans_table": 5, "calibration_quantile": QUANTILE, "windows": {}}
    for col in WINDOWS:
        w = d[d["window"] == col].reset_index(drop=True)
        res = {"n_cryptic_numts": int((w["set"] == "cryptic_numt").sum()), "n_test_mt": int((w["set"] == "test_mt").sum())}
        res["coil_default_flags"] = summarise(w, w["indel"] | w["stops"])
        res["coil_triple_translate_flags"] = summarise(w, w["indel_tt"] | w["stops_tt"])
        cut = float(np.quantile(w.loc[w["set"] == "calib_mt", "aa_score_tt"], 1 - QUANTILE))
        res["coil_score_calibrated"] = {"aa_score_cutoff": round(cut, 3), **summarise(w, w["aa_score_tt"] < cut)}
        out["windows"][col] = res
        print(col, json.dumps(res), flush=True)

    wet = d[d["window"] == "native"]
    for name, flag_cols in [("coil_default_flags", ("indel", "stops")), ("coil_triple_translate_flags", ("indel_tt", "stops_tt"))]:
        f = wet[flag_cols[0]] | wet[flag_cols[1]]
        out.setdefault("protocol_d", {})[name] = {
            "wetlab_mt_rejection": round(float(f[wet["set"] == "wetlab_short_amplicon"].mean()), 4),
            "pcr_numt_cryptic_flagged": int(f[wet["set"] == "wetlab_pcr_numt_cryptic"].sum()),
            "pcr_numt_obvious_flagged": int(f[wet["set"] == "wetlab_pcr_numt_obvious"].sum()),
        }
    out["protocol_d"]["n"] = {k: int(v) for k, v in wet["set"].value_counts().items()}
    print("protocol_d", json.dumps(out["protocol_d"]), flush=True)
    (TABLES / "V12_coil_Baseline.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
