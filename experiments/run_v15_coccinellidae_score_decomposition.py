"""Why does the PSSM + GC1/GC2 NUMT gate reject authentic Coccinellidae mtDNA? (post-hoc, review round 22)

The gate score (manuscript Eq. 3; codonconformal_coi.gate.numt_score) is the mean PSSM negative log-likelihood
of the anchored amino acids plus GC_WEIGHT x (|GC1 - reference mean| + |GC2 - reference mean|). For the 2,330
unseen mitochondrial test haplotypes of Protocol C, with the frozen profile and tau_NUMT, this audit splits each
score into its two terms and compares Coccinellidae with all other families:
  1. mean amino-acid NLL term, signed GC1 and GC2 deviations and GC term,
  2. among rejected Coccinellidae, how many exceed tau on the amino-acid term alone, and how many would still be
     rejected if their GC term were replaced by the median GC term of other families,
  3. the amino-acid sites whose PSSM penalty differs most between Coccinellidae and other families.
Frame/stop failures and UCHIME-ref flags are counted separately (they do not depend on the score).
It then compares the frozen gate with an amino-acid-only gate (the same rule without the GC1/GC2 term), its
threshold set at the same 96.2% quantile of the same calibration haplotypes, both combined with the Table-5 frame
check and UCHIME-ref as in Protocols C and D: cryptic-NUMT recall (all hosts, without Harmonia axyridis, hosts
whose own NCBI mtDNA the gate retains), retention of unseen mitochondrial haplotypes and Coccinellidae rejection,
and on Protocol D the deposited cryptic PCR NUMTs and wet-lab retention. The frozen gate must reproduce Table 5
and Table 6.
Output: outputs/tables/V15_Coccinellidae_Score_Decomposition.json and .csv (Table S14)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_v9_numt_lineage_audit import window_slice  # noqa: E402
from run_v10_numt_own_species_control import own_species_haplotypes  # noqa: E402
from run_v12_coil_baseline import summarise  # noqa: E402

from codonconformal_coi.anchoring import AA_TO_IDX, fit_reference_profile  # noqa: E402
from codonconformal_coi.gate import (  # noqa: E402
    GC_WEIGHT,
    NUMT_QUANTILE,
    calibrate_numt_threshold,
    has_stop_or_frameshift,
    numt_score,
    run_uchime_ref,
)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
WINDOWS = ["folmer_658", "bf3_br2_418", "leray_313"]
LADYBIRDS = "Coccinellidae"
MIN_LEN = {"folmer_658": 500, "bf3_br2_418": 360, "leray_313": 250}
RULES = ("aa_plus_gc_frozen", "aa_only")


def decompose(seq: str, profile) -> dict | None:
    """The two terms of numt_score for a read that passes the frame checks; None for frame failures."""
    frame_fail, score, info = numt_score(seq, profile)
    if frame_fail:
        return None
    ts, span = int(info["ts"]), int(info["span_aa"])
    aa_sub = info["anchored_aa"][ts : ts + span]
    nt_sub = info["anchored_nt"][1 + 3 * ts : 1 + 3 * ts + 3 * span]
    site_pen = np.full(profile.log_pssm.shape[0], np.nan)
    for k, a in enumerate(aa_sub):
        site_pen[ts + k] = -profile.log_pssm[ts + k, AA_TO_IDX.get(a, AA_TO_IDX["X"])]
    nll = float(np.nansum(site_pen) / span)
    d1 = sum(c in "GC" for c in nt_sub[0::3]) / span - float(profile.gc1[ts : ts + span].mean())
    d2 = sum(c in "GC" for c in nt_sub[1::3]) / span - float(profile.gc2[ts : ts + span].mean())
    gc_term = GC_WEIGHT * (abs(d1) + abs(d2))
    assert abs(nll + gc_term - score) < 1e-9, (nll, gc_term, score)
    return {"score": score, "nll": nll, "d_gc1": d1, "d_gc2": d2, "gc_term": gc_term, "site_pen": site_pen}


def two_scores(seq: str, profile) -> tuple[bool, float, float]:
    """(frame_fail, frozen AA+GC score, AA-only score); frame failures get the gate's rejection score."""
    p = decompose(seq, profile)
    if p is None:
        _, rejected, _ = numt_score(seq, profile)
        return True, rejected, rejected
    return False, p["score"], p["nll"]


def rule_comparison(df: pd.DataFrame, ref: pd.DataFrame, profile) -> dict:
    """Frozen AA+GC gate vs. AA-only gate on Protocol C sets and Protocol D."""
    numts = pd.read_parquet(ROOT / "data/processed/coleoptera_52genomes_clean_unique_numts_v3.parquet")
    wet = pd.read_parquet(ROOT / "data/processed/coleoptera_wetlab_external_validation_v4.parquet")
    own = own_species_haplotypes()
    cal = df[df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])]
    tst = df[df["split_global"].isin(["test_unseen_species", "test_unseen_genus"])]
    published_c = json.loads((TABLES / "V3_ProtocolC_52Genomes_NUMT_and_Chimera_Gate.json").read_text())["windows"]
    published_d = json.loads((TABLES / "V4_ProtocolD_WetLab_Summary.json").read_text())
    out: dict = {"protocol_c": {}, "protocol_d": {}}
    for col in WINDOWS:
        rows = [{"set": "test_mt", "group": f, "seq": s} for f, s in zip(tst["family"], tst[col], strict=True)]
        rows += [{"set": "own_mt", "group": h, "seq": s} for h, s in zip(own["host"], own[col], strict=True)]
        seg = numts["sequence"].map(lambda s, c=col: window_slice(s, c))
        keep = (seg.str.len() >= MIN_LEN[col]) & ~seg.map(has_stop_or_frameshift)
        rows += [
            {"set": "cryptic_numt", "group": h, "seq": s}
            for h, s in zip(numts.loc[keep, "host_species"], seg[keep], strict=True)
        ]
        d = pd.DataFrame(rows)
        sc = [two_scores(s, profile) for s in d["seq"]]
        cal_sc = [two_scores(s, profile) for s in cal[col]]
        base = np.array([s[0] for s in sc]) | run_uchime_ref(ref, d["seq"].tolist())["uchime_flag"].to_numpy()
        res = {}
        for i, rule in enumerate(RULES, start=1):
            tau = float(np.quantile([s[i] for s in cal_sc], NUMT_QUANTILE))
            flag = base | (np.array([s[i] for s in sc]) > tau)
            res[rule] = {"tau": round(tau, 4), **summarise(d, pd.Series(flag))}
        pub = published_c[col]
        assert abs(res[RULES[0]]["mt_retention"] - pub["true_unseen_beetle_retention_ours"]) < 5e-4, (col, res)
        assert abs(res[RULES[0]]["cryptic_recall"] - pub["recall_cryptic_numt_ours_overall"]) < 5e-4, (col, res)
        out["protocol_c"][col] = res
        print(col, json.dumps(res), flush=True)

    # Protocol D: threshold from the pooled 313/418 bp calibration haplotypes, as in run_v4_protocol_d.py.
    pool = pd.concat([cal["leray_313"], cal["bf3_br2_418"]]).tolist()
    pool_sc = [two_scores(s, profile) for s in pool]
    bio = wet[wet["record_type"] == "wetlab_short_amplicon"]["sequence"].tolist()
    pcr = wet[wet["record_type"].str.startswith("wetlab_pcr_numt")]["sequence"].tolist()
    sb, sp = [two_scores(s, profile) for s in bio], [two_scores(s, profile) for s in pcr]
    ub = run_uchime_ref(ref, bio)["uchime_flag"].to_numpy()
    up = run_uchime_ref(ref, pcr)["uchime_flag"].to_numpy()
    cryptic = ~np.array([s[0] for s in sp])
    for i, rule in enumerate(RULES, start=1):
        tau = float(np.quantile([s[i] for s in pool_sc], NUMT_QUANTILE))
        fb = np.array([s[0] or s[i] > tau for s in sb]) | ub
        fp = np.array([s[0] or s[i] > tau for s in sp]) | up
        out["protocol_d"][rule] = {
            "tau": round(tau, 4),
            "pcr_numts_flagged": int(fp.sum()),
            "n_pcr_numts": len(pcr),
            "cryptic_pcr_numts_flagged": int(fp[cryptic].sum()),
            "n_cryptic_pcr_numts": int(cryptic.sum()),
            "wetlab_retention": round(float(1 - fb.mean()), 4),
        }
    frozen = out["protocol_d"][RULES[0]]
    assert frozen["cryptic_pcr_numts_flagged"] == round(published_d["wetlab_pcr_cryptic_numt_recall_ours"] * 5), frozen
    assert abs(frozen["wetlab_retention"] - published_d["wetlab_short_coi_retention_ours"]) < 5e-4, frozen
    print("protocol_d", json.dumps(out["protocol_d"]), flush=True)
    return out


def summary(rows: list[dict]) -> dict:
    return {
        "n_scored": len(rows),
        "mean_nll": round(float(np.mean([r["nll"] for r in rows])), 4),
        "mean_d_gc1": round(float(np.mean([r["d_gc1"] for r in rows])), 4),
        "mean_d_gc2": round(float(np.mean([r["d_gc2"] for r in rows])), 4),
        "mean_gc_term": round(float(np.mean([r["gc_term"] for r in rows])), 4),
        "median_gc_term": round(float(np.median([r["gc_term"] for r in rows])), 4),
    }


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    v9 = json.loads((TABLES / "V9_NUMT_Lineage_Audit.json").read_text())["windows"]
    ref = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal = df[df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])].reset_index(drop=True)
    tst = df[df["split_global"].isin(["test_unseen_species", "test_unseen_genus"])].reset_index(drop=True)
    profile = fit_reference_profile(ref)
    ladybird = (tst["family"] == LADYBIRDS).to_numpy()

    out: dict = {
        "n_test_ladybird": int(ladybird.sum()),
        "n_test_other": int((~ladybird).sum()),
        "n_ref_ladybird": int((ref["family"] == LADYBIRDS).sum()),
        "n_ref_total": int(len(ref)),
        "gc_weight": GC_WEIGHT,
        "windows": {},
    }
    for col in WINDOWS:
        tau = calibrate_numt_threshold(cal[col].tolist(), profile)
        assert abs(round(tau, 4) - v9[col]["tau_numt"]) < 1e-4, (col, tau)
        parts = [decompose(s, profile) for s in tst[col]]
        lb = [p for p, m in zip(parts, ladybird, strict=True) if p is not None and m]
        ot = [p for p, m in zip(parts, ladybird, strict=True) if p is not None and not m]
        other_median_gc = float(np.median([p["gc_term"] for p in ot]))
        lb_rej = [p for p in lb if p["score"] > tau]
        ot_rej = [p for p in ot if p["score"] > tau]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # sites outside every anchored span
            pen_lb = np.nanmean(np.vstack([p["site_pen"] for p in lb]), axis=0)
            pen_ot = np.nanmean(np.vstack([p["site_pen"] for p in ot]), axis=0)
        diff = pen_lb - pen_ot
        top = [int(i) for i in np.argsort(-np.nan_to_num(diff, nan=-np.inf))[:5]]
        out["windows"][col] = {
            "tau_numt": round(float(tau), 4),
            "ladybird": summary(lb),
            "other": summary(ot),
            "ladybird_frame_fail": int(sum(p is None for p, m in zip(parts, ladybird, strict=True) if m)),
            "ladybird_score_rejected": len(lb_rej),
            "ladybird_score_rejection": round(len(lb_rej) / len(lb), 4),
            "other_score_rejection": round(len(ot_rej) / len(ot), 4),
            "ladybird_rejected_nll_alone_over_tau": int(sum(p["nll"] > tau for p in lb_rej)),
            "ladybird_rejected_if_gc_term_at_other_median": int(sum(p["nll"] + other_median_gc > tau for p in lb_rej)),
            "other_median_gc_term": round(other_median_gc, 4),
            "top_sites_ladybird_minus_other_penalty": [
                {"codon_site": i + 1, "ladybird": round(float(pen_lb[i]), 3), "other": round(float(pen_ot[i]), 3)}
                for i in top
            ],
        }
        print(col, json.dumps(out["windows"][col]), flush=True)
    out["gc_term_ablation"] = rule_comparison(df, ref, profile)
    (TABLES / "V15_Coccinellidae_Score_Decomposition.json").write_text(json.dumps(out, indent=2) + "\n")
    rows = []
    for col, w in out["windows"].items():
        for group, key in (("Coccinellidae", "ladybird"), ("other_families", "other")):
            s = w[key]
            rows.append(
                {
                    "analysis": "score_decomposition",
                    "window": col,
                    "family_group": group,
                    "n_unseen_mt_haplotypes": s["n_scored"],
                    "tau_numt": w["tau_numt"],
                    "mean_aa_pssm_nll": s["mean_nll"],
                    "mean_gc1_minus_reference": s["mean_d_gc1"],
                    "mean_gc2_minus_reference": s["mean_d_gc2"],
                    "mean_gc_term": s["mean_gc_term"],
                    "score_rejection": w["ladybird_score_rejection" if key == "ladybird" else "other_score_rejection"],
                    "rejected_on_aa_term_alone": w["ladybird_rejected_nll_alone_over_tau"] if key == "ladybird" else "",
                    "rejected_if_gc_term_at_other_median": (
                        w["ladybird_rejected_if_gc_term_at_other_median"] if key == "ladybird" else ""
                    ),
                }
            )
    abl = out["gc_term_ablation"]
    for col, res in abl["protocol_c"].items():
        for rule, r in res.items():
            rows.append(
                {
                    "analysis": "gc_term_ablation_protocol_c",
                    "window": col,
                    "rule": rule,
                    "tau_numt": r["tau"],
                    "cryptic_recall": r["cryptic_recall"],
                    "cryptic_recall_excl_harmonia": r["cryptic_recall_excl_harmonia"],
                    "cryptic_recall_own_mt_retained_hosts": r["cryptic_recall_own_mt_retained_hosts"],
                    "mt_retention": r["mt_retention"],
                    "mt_coccinellidae_rejection": r["mt_coccinellidae_rejection"],
                    "mt_other_rejection": r["mt_other_rejection"],
                }
            )
    for rule, r in abl["protocol_d"].items():
        rows.append(
            {
                "analysis": "gc_term_ablation_protocol_d",
                "window": "native_300_432bp",
                "rule": rule,
                "tau_numt": r["tau"],
                "pcr_numts_flagged": f"{r['pcr_numts_flagged']}/{r['n_pcr_numts']}",
                "cryptic_pcr_numts_flagged": f"{r['cryptic_pcr_numts_flagged']}/{r['n_cryptic_pcr_numts']}",
                "mt_retention": r["wetlab_retention"],
            }
        )
    pd.DataFrame(rows).to_csv(TABLES / "V15_Coccinellidae_Score_Decomposition.csv", index=False)


if __name__ == "__main__":
    main()
