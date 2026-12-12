"""Protocol C window audit: 3'-terminal slices (as published) vs. Folmer-coordinate windows, and a paired same-locus test.

The published Protocol C (run_v4_protocols_abc.py) scores each chromosomal NUMT on its 3'-terminal 418 or
313 bp (or the whole locus if shorter). That equals the BF3/BR2 or Leray window only for loci that reach the
Folmer 3' end. This audit
  1. re-scores the published slices with the production gate to confirm it reproduces Table 5,
  2. re-scores every locus that fully covers a window, sliced at that window's Folmer coordinates,
  3. follows the loci that cover the whole Folmer region through all three windows (paired test of
     whether shorter windows make more loci IPSC-free).
Outputs: outputs/tables/V8_NUMT_Window_Audit.json and V8_NUMT_Paired_Windows.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from codonconformal_coi.anchoring import fit_reference_profile
from codonconformal_coi.gate import calibrate_numt_threshold, has_stop_or_frameshift, numt_score, run_uchime_ref

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
WINDOWS = {"folmer_658": (0, 658, 500), "bf3_br2_418": (240, 658, 360), "leray_313": (345, 658, 250)}
EDGE_TOL = 6  # bp of a window edge a locus may miss and still count as covering it (primer-trimming tolerance)
HARMONIA = "Harmonia axyridis"


def coordinate_slice(seq: str, qstart: int, qend: int, w0: int, w1: int) -> str | None:
    """Slice an ungapped NUMT hit (query-oriented, Folmer 1-based qstart..qend) to Folmer window [w0, w1)."""
    if qstart - 1 > w0 + EDGE_TOL or qend < w1 - EDGE_TOL:
        return None
    a = max(0, w0 - (qstart - 1))
    b = min(len(seq), w1 - (qstart - 1))
    return seq[a:b]


def gate_eval(seqs: list[str], hosts: np.ndarray, pident: np.ndarray, ctrl_scores: np.ndarray, tau: float, ref) -> dict:
    orf_bad = np.array([has_stop_or_frameshift(s) for s in seqs], dtype=bool)
    cryp = ~orf_bad
    out = {"n_loci": len(seqs), "n_cryptic": int(cryp.sum()), "cryptic_fraction": round(float(cryp.mean()), 4) if len(seqs) else None,
           "n_cryptic_host_species": int(len(set(hosts[cryp])))}
    if cryp.sum() == 0:
        return out
    cs = [s for s, c in zip(seqs, cryp, strict=False) if c]
    sc = np.array([numt_score(s, PROFILE)[1] for s in cs])
    uch = run_uchime_ref(ref, cs)["uchime_flag"].to_numpy()
    flag = uch | (sc > tau)
    nh = hosts[cryp] != HARMONIA
    div = pident[cryp] < 94.0

    def auc(mask):
        if mask.sum() == 0:
            return None
        y = np.r_[np.zeros(len(ctrl_scores)), np.ones(int(mask.sum()))]
        return round(float(roc_auc_score(y, np.r_[ctrl_scores, sc[mask]])), 4)

    out.update({
        "n_cryptic_non_harmonia": int(nh.sum()),
        "recall_gate": round(float(flag.mean()), 4),
        "recall_gate_non_harmonia": round(float(flag[nh].mean()), 4) if nh.any() else None,
        "recall_gate_diverged_lt94": round(float(flag[div].mean()), 4) if div.any() else None,
        "recall_uchime_only": round(float(uch.mean()), 4),
        "auroc": auc(np.ones(len(sc), dtype=bool)),
        "auroc_non_harmonia": auc(nh),
    })
    return out


if __name__ == "__main__":
    bench = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    numts = pd.read_parquet(ROOT / "data/processed/coleoptera_52genomes_clean_unique_numts_v3.parquet")
    ref = bench[bench["split_global"] == "ref_train"].reset_index(drop=True)
    cal_bio = bench[bench["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])]
    tst_bio = bench[bench["split_global"].isin(["test_unseen_species", "test_unseen_genus"])]
    PROFILE = fit_reference_profile(ref)
    hosts_all = numts["host_species"].to_numpy()
    pid_all = numts["pct_identity_mt"].astype(float).to_numpy()

    result = {"edge_tolerance_bp": EDGE_TOL, "published_3prime_slices": {}, "coordinate_windows": {}, "paired_full_span": {}}
    sliced_by_window = {}
    for col, (w0, w1, min_len) in WINDOWS.items():
        tau = calibrate_numt_threshold(cal_bio[col].tolist(), PROFILE)
        ctrl = np.array([numt_score(s, PROFILE)[1] for s in tst_bio[col]])
        retention = float((ctrl <= tau).mean())
        # 1. published slicing (seq[:658] / seq[-418:] / seq[-313:], loci with length >= min_len)
        span = w1 - w0
        pub = [s[:658] if col == "folmer_658" else s[-span:] for s in numts["sequence"]]
        keep = np.array([len(s) >= min_len for s in pub])
        result["published_3prime_slices"][col] = {"tau": round(tau, 4), "control_retention_score_only": round(retention, 4),
                                                   **gate_eval([s for s, k in zip(pub, keep, strict=False) if k], hosts_all[keep], pid_all[keep], ctrl, tau, ref)}
        # 2. Folmer-coordinate windows on loci covering the window
        cs = [coordinate_slice(s, int(a), int(b), w0, w1) for s, a, b in zip(numts["sequence"], numts["folmer_qstart"], numts["folmer_qend"], strict=False)]
        cov = np.array([c is not None for c in cs])
        sliced_by_window[col] = cs
        result["coordinate_windows"][col] = gate_eval([c for c in cs if c is not None], hosts_all[cov], pid_all[cov], ctrl, tau, ref)
        print(col, "published:", result["published_3prime_slices"][col]["n_cryptic"], "/", result["published_3prime_slices"][col]["n_loci"],
              "| coordinate:", result["coordinate_windows"][col]["n_cryptic"], "/", result["coordinate_windows"][col]["n_loci"], flush=True)

    # 3. paired: loci covering the whole Folmer region, followed through all windows
    full = np.array([c is not None for c in sliced_by_window["folmer_658"]])
    rows = []
    for i in np.flatnonzero(full):
        row = {"numt_id": numts.at[i, "numt_id"], "host_species": hosts_all[i], "pct_identity_mt": pid_all[i]}
        for col in WINDOWS:
            row[f"ipsc_free_{col}"] = not has_stop_or_frameshift(sliced_by_window[col][i])
        rows.append(row)
    paired = pd.DataFrame(rows)
    paired.to_csv(TABLES / "V8_NUMT_Paired_Windows.csv", index=False)
    f658, b418, l313 = (paired[f"ipsc_free_{c}"] for c in WINDOWS)
    result["paired_full_span"] = {
        "n_loci": int(len(paired)),
        "ipsc_free_folmer_658": int(f658.sum()), "ipsc_free_bf3_br2_418": int(b418.sum()), "ipsc_free_leray_313": int(l313.sum()),
        "gained_in_418_not_658": int((b418 & ~f658).sum()), "gained_in_313_not_658": int((l313 & ~f658).sum()),
        "lost_in_313_but_free_in_658": int((~l313 & f658).sum()),
    }
    (TABLES / "V8_NUMT_Window_Audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["paired_full_span"], indent=2))
