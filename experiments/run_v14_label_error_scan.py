"""Benchmark label-error scan (report only; no record is removed or relabelled).

Two benchmark records labelled Harmonia axyridis (MW085141, PX608098) match hoverfly and ant COI. This scan
estimates how many other records may carry a wrong label (or belong to cryptic species complexes), using ungapped identity over the 658 bp
Folmer region (all haplotypes share Folmer coordinates; N and other ambiguity codes are ignored):
  1. outliers        - best identity to any other benchmark haplotype below 75% (candidate non-beetle or
                       heavily contaminated sequences; at 80% isolated beetle lineages are caught as well),
  2. family_conflict - nearest neighbour at >= 97% identity belongs to a different family, while the best
                       match within the record's own family is below 90%,
  3. species_conflict - the species has other haplotypes in the benchmark, the best identity to any of them is
                       below 90%, and the nearest neighbour belongs to another genus.
Output: outputs/tables/V14_Label_Error_Scan.json and V14_Label_Error_Candidates.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
OUTLIER_MAX = 0.75
CONFLICT_NN = 0.97
CONFLICT_OWN = 0.90
SPECIES_OWN = 0.90
KNOWN = ("MW085141", "PX608098")


def encode(seqs: list[str]) -> np.ndarray:
    lut = np.full(256, 0, dtype=np.uint8)
    for i, c in enumerate("ACGT", start=1):
        lut[ord(c)] = i
    return np.stack([lut[np.frombuffer(s.upper().encode("ascii"), dtype=np.uint8)] for s in seqs])


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet").reset_index(drop=True)
    x = encode(df["folmer_658"].tolist())
    fam = df["family"].to_numpy()
    spp = df["species"].to_numpy()
    gen = df["genus"].to_numpy()
    n = len(df)
    onehot = np.stack([(x == k) for k in range(1, 5)], axis=2).astype(np.float32).reshape(n, -1)
    valid = (x > 0).astype(np.float32)
    best_any = np.zeros(n)
    best_own = np.zeros(n)
    best_sp = np.full(n, np.nan)
    nn_gen = np.empty(n, dtype=object)
    nn_fam = np.empty(n, dtype=object)
    nn_acc = np.empty(n, dtype=object)
    for s in range(0, n, 512):
        e = min(n, s + 512)
        same = onehot[s:e] @ onehot.T
        cols = valid[s:e] @ valid.T
        ident = np.where(cols >= 400, same / np.maximum(cols, 1), 0.0)
        ident[np.arange(e - s), np.arange(s, e)] = -1.0
        j = ident.argmax(axis=1)
        best_any[s:e] = ident[np.arange(e - s), j]
        nn_fam[s:e] = fam[j]
        nn_acc[s:e] = df["accession"].to_numpy()[j]
        nn_gen[s:e] = gen[j]
        sp_ident = np.where(spp[None, :] == spp[s:e, None], ident, -1.0).max(axis=1)
        best_sp[s:e] = np.where(sp_ident >= 0, sp_ident, np.nan)
        own = np.where(fam[None, :] == fam[s:e, None], ident, -1.0)
        best_own[s:e] = own.max(axis=1)

    out = df[["accession", "family", "genus", "species", "split_global"]].copy()
    out["best_identity_any"] = best_any.round(4)
    out["best_identity_own_family"] = best_own.round(4)
    out["best_identity_own_species"] = np.round(best_sp, 4)
    out["nearest_family"] = nn_fam
    out["nearest_accession"] = nn_acc
    outlier = best_any < OUTLIER_MAX
    conflict = (best_any >= CONFLICT_NN) & (nn_fam != fam) & (best_own < CONFLICT_OWN)
    sp_conflict = ~np.isnan(best_sp) & (np.nan_to_num(best_sp, nan=1.0) < SPECIES_OWN) & (nn_gen != gen)
    out["flag"] = np.where(outlier, "outlier", np.where(conflict, "family_conflict", np.where(sp_conflict, "species_conflict", "")))
    cand = out[out["flag"] != ""].sort_values(["flag", "best_identity_any"])
    cand.to_csv(TABLES / "V14_Label_Error_Candidates.csv", index=False)
    acc_base = out["accession"].str.split(".").str[0]
    summary = {
        "n_haplotypes": int(n),
        "thresholds": {"outlier_best_identity_below": OUTLIER_MAX, "conflict_nn_identity_at_least": CONFLICT_NN,
                       "conflict_own_family_below": CONFLICT_OWN, "species_own_below": SPECIES_OWN},
        "n_outliers": int(outlier.sum()),
        "n_family_conflicts": int((conflict & ~outlier).sum()),
        "n_species_conflicts": int((sp_conflict & ~conflict & ~outlier).sum()),
        "n_candidates": int(len(cand)),
        "candidate_rate": round(float(len(cand) / n), 5),
        "candidates_by_split": cand["split_global"].value_counts().to_dict(),
        "known_misidentified_detected": {a: str(out.loc[acc_base == a, "flag"].iloc[0]) or "not flagged"
                                         for a in KNOWN if (acc_base == a).any()},
        "best_identity_any_quantiles": {q: round(float(np.quantile(best_any, q)), 4) for q in (0.001, 0.01, 0.05, 0.5)},
    }
    print(json.dumps(summary, indent=1))
    (TABLES / "V14_Label_Error_Scan.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
