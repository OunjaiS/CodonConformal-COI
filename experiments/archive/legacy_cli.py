"""Command-Line Interface (`codonconformal-coi`) for GPU-Free Coleoptera COI Authentication & Conformal Assignment.

Implements the complete `CodonConformal-COI` pipeline ("Tree-Independent at Runtime, Tree-Ready Downstream"):
  1. Blind 6-frame 219-site `COX1` amino-acid PSSM Folmer coordinate anchoring (0-bp precision, no primer metadata).
  2. Unified Stage-1 Anomaly Gate (`Table-5 ORF/Frameshift + VSEARCH UCHIME-ref + COX1 PSSM & Transmembrane GC1/GC2`).
  3. Hierarchical Learn-Then-Test Beta-UCB Conformal Risk Control (`Family -> Genus -> Species`, `alpha = 0.05`,
     `conf_level = 0.85`), with optional unlabeled Saerens-EM Prior-Shift adaptation (`--prior-shift`) for tropical
     or under-sampled dark-taxa surveys.
  4. Optional `--export-dark-taxa-dir` writing authenticated, NUMT-screened unassigned dark-taxa FASTA bundles
     partitioned by risk-controlled Family for downstream mitogenome phylogenetic placement (e.g., EPA-ng / IQ-TREE).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from Bio import SeqIO
from Bio.Seq import Seq
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v3b_calibration_and_numt_cleanup import fit_codon_conformal_hybrid  # noqa: E402
from experiments.run_v3_benchmark import (  # noqa: E402
    AA_TO_IDX,
    RANKS_V3,
    extract_codon_and_foundation_features,
    fit_coleoptera_pssm,
    pssm_blind_anchor_batch,
    pssm_blind_anchor_single,
)
from experiments.lib.data.amplicon_slicer import TRIBOLIUM_FOLMER_219AA, _ALIGNER, translate_table5_safe  # noqa: E402
from experiments.lib.models.rdp_uchime_baselines import RDPNaiveBayes8mer, run_vsearch_uchime_ref  # noqa: E402


def _window_has_stop_or_frameshift_cli(raw_seq: str) -> bool:
    clean = "".join(c for c in raw_seq.upper() if c in "ACGTRYSWKMBDHVN")
    if len(clean) < 180:
        return True
    best = None
    for s_cand in (clean, str(Seq(clean).reverse_complement())):
        for frame in (0, 1, 2):
            prot, stops = translate_table5_safe(s_cand, frame=frame)
            if len(prot) < 60:
                continue
            aln = _ALIGNER.align(TRIBOLIUM_FOLMER_219AA, prot)[0]
            tb, qb = aln.aligned
            if not len(tb):
                continue
            ts, te = int(tb[0][0]), int(tb[-1][1])
            qs, qe = int(qb[0][0]), int(qb[-1][1])
            span = te - ts
            if span < 55:
                continue
            has_gap = (qe - qs) != span or len(tb) > 1
            sc = float(aln.score) - 25.0 * stops - (15.0 if has_gap else 0.0)
            if best is None or sc > best[0]:
                best = (sc, stops, has_gap)
    if best is None:
        return True
    return bool(best[1] > 0 or best[2])


def _score_biophysical_numt(raw_seq: str, pssm: np.ndarray, gc1_ref: np.ndarray, gc2_ref: np.ndarray) -> tuple[bool, float, dict]:
    orf_bad = _window_has_stop_or_frameshift_cli(raw_seq)
    d = pssm_blind_anchor_single(raw_seq, pssm)
    span = int(d["span_aa"])
    if orf_bad or d["stops"] > 0 or d["has_gap"] or span < 60:
        return True, 50.0, d
    ts = int(d["ts"])
    aa_sub = d["anchored_aa"][ts : ts + span]
    nt_pos = 1 + 3 * ts
    nt_sub = d["anchored_nt"][nt_pos : nt_pos + 3 * span]
    if len(nt_sub) < 3 * span:
        return True, 50.0, d
    nll = sum(-pssm[ts + k, AA_TO_IDX.get(a, AA_TO_IDX["X"])] for k, a in enumerate(aa_sub)) / span
    obs_gc1 = sum(c in "GC" for c in nt_sub[0::3]) / span
    obs_gc2 = sum(c in "GC" for c in nt_sub[1::3]) / span
    gc12_dev = abs(obs_gc1 - float(gc1_ref[ts : ts + span].mean())) + abs(obs_gc2 - float(gc2_ref[ts : ts + span].mean()))
    return False, float(nll + 3.0 * gc12_dev), d


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="codonconformal-coi",
        description="GPU-Free Biophysical Codon Geometry, Cryptic NUMT Filtering & Conformal Risk Control for Coleoptera COI Metabarcoding.",
    )
    p.add_argument("--query", type=Path, required=True, help="Input query COI amplicon FASTA file (any length >= 250 bp, unaligned).")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output TSV table with Stage-1 authentication and conformal taxonomy.")
    p.add_argument(
        "--benchmark-parquet",
        type=Path,
        default=ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet",
        help="Path to curated Coleoptera reference/calibration parquet (default: built-in Protocol A database).",
    )
    p.add_argument(
        "--amplicon-profile",
        choices=["auto", "leray_313", "bf3_br2_418", "folmer_658"],
        default="auto",
        help="Calibration window profile (default: 'auto' selects from median query length).",
    )
    p.add_argument("--alpha", type=float, default=0.05, help="Target finite-sample False Discovery Rate bound (default: 0.05).")
    p.add_argument("--conf-level", type=float, default=0.85, help="Beta-UCB confidence level 1 - delta (default: 0.85).")
    p.add_argument(
        "--prior-shift",
        action="store_true",
        help="Enable unlabeled Saerens-EM prior-shift adaptation for tropical or high-novelty dark-taxa surveys.",
    )
    p.add_argument(
        "--export-dark-taxa-dir",
        type=Path,
        default=None,
        help="Optional directory to export authenticated, NUMT-free unassigned dark-taxa FASTA files partitioned by Family for downstream mitogenome phylogenetic placement.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()

    if not args.query.exists():
        raise FileNotFoundError(f"Query FASTA not found: {args.query}")
    if not args.benchmark_parquet.exists():
        raise FileNotFoundError(f"Reference/calibration parquet not found: {args.benchmark_parquet}")

    records = list(SeqIO.parse(str(args.query), "fasta"))
    if not records:
        raise ValueError(f"No FASTA records found in {args.query}")

    q_ids = [r.id for r in records]
    q_seqs = [str(r.seq).upper().strip() for r in records]
    med_len = int(np.median([len(s) for s in q_seqs]))

    if args.amplicon_profile == "auto":
        cal_col = "leray_313" if med_len < 365 else ("bf3_br2_418" if med_len < 520 else "folmer_658")
    else:
        cal_col = args.amplicon_profile

    df = pd.read_parquet(args.benchmark_parquet)
    ref_df = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_df = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)

    pssm, gc1_ref, gc2_ref = fit_coleoptera_pssm(ref_df)
    ref_taxa = {r: set(ref_df[r]) for r in RANKS_V3}
    cal_in_ref = {r: cal_df[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_V3}
    ref_nt = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_df["folmer_658"]], dtype=np.uint8)
    ref_aa = np.array([np.frombuffer(translate_table5_safe(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_df["folmer_658"]], dtype=np.uint8)

    # Stage 1: Unified Pre-Phylogenetic Biophysical Gate (ORF + UCHIME-ref + COX1 PSSM/GC1-2)
    cal_bio = cal_df[cal_df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])]
    tau_numt = float(np.quantile([_score_biophysical_numt(s, pssm, gc1_ref, gc2_ref)[1] for s in cal_bio[cal_col]], 0.962))

    q_stage1 = [_score_biophysical_numt(s, pssm, gc1_ref, gc2_ref) for s in q_seqs]
    uch_q = run_vsearch_uchime_ref(ref_df, q_seqs)

    gate_status = []
    s_numt_vals = []
    offsets = []
    spans = []
    for i, (orf_bad, s_val, d_info) in enumerate(q_stage1):
        s_numt_vals.append(round(s_val, 4))
        offsets.append(int(d_info["inferred_nt_offset"]))
        spans.append(int(d_info["span_aa"]))
        if orf_bad:
            gate_status.append("REJECT_OBVIOUS_NUMT_OR_FRAMESHIFT")
        elif bool(uch_q.loc[i, "uchime_flag"]):
            gate_status.append("REJECT_PCR_CHIMERA")
        elif s_val > tau_numt:
            gate_status.append("REJECT_CRYPTIC_NUMT_BIOPHYSICAL")
        else:
            gate_status.append("PASS_AUTHENTIC_MTDNA")

    # Stage 2: Codon-Position Geometry + Congeneric 8-mer Profile + Conformal Risk Control
    _, cal_qnt, cal_qaa, _, _ = pssm_blind_anchor_batch(cal_df[cal_col].tolist(), pssm)
    _, q_qnt, q_qaa, _, _ = pssm_blind_anchor_batch(q_seqs, pssm)

    cp, cf = extract_codon_and_foundation_features(ref_df, ref_nt, ref_aa, cal_qnt, cal_qaa, mode="3_CodonConformal_Full_GPUFree")
    qp, qf = extract_codon_and_foundation_features(ref_df, ref_nt, ref_aa, q_qnt, q_qaa, mode="3_CodonConformal_Full_GPUFree")

    rdp = RDPNaiveBayes8mer().fit(ref_df, seq_col="folmer_658")
    rdp_cal = rdp.predict(cal_df[cal_col].tolist(), n_boot=100, cutoff=None, seed=2026)
    rdp_q = rdp.predict(q_seqs, n_boot=100, cutoff=None, seed=2026)

    crc_preds, q_probs, _ = fit_codon_conformal_hybrid(
        cp,
        cf,
        qp,
        qf,
        cal_df,
        cal_in_ref,
        cal_rdp=rdp_cal,
        tst_rdp=rdp_q,
        alpha=args.alpha,
        conf_level=args.conf_level,
        use_prior_shift=args.prior_shift,
    )

    out_rows = []
    for i, qid in enumerate(q_ids):
        passed = gate_status[i] == "PASS_AUTHENTIC_MTDNA"
        pf = crc_preds.loc[i, "family"] if passed else "FILTERED_ARTEFACT"
        pg = crc_preds.loc[i, "genus"] if passed else "FILTERED_ARTEFACT"
        ps = crc_preds.loc[i, "species"] if passed else "FILTERED_ARTEFACT"
        out_rows.append(
            {
                "query_id": qid,
                "length_bp": len(q_seqs[i]),
                "inferred_folmer_offset": offsets[i],
                "span_codons": spans[i],
                "stage1_status": gate_status[i],
                "s_numt_score": s_numt_vals[i],
                "tau_numt_threshold": round(tau_numt, 4),
                "pred_family": pf,
                "prob_family": round(float(q_probs["family"][i]), 4),
                "pred_genus": pg,
                "prob_genus": round(float(q_probs["genus"][i]), 4),
                "pred_species": ps,
                "prob_species": round(float(q_probs["species"][i]), 4),
            }
        )

    out_df = pd.DataFrame(out_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, sep="\t", index=False)

    n_dark_exported = 0
    if args.export_dark_taxa_dir is not None:
        args.export_dark_taxa_dir.mkdir(parents=True, exist_ok=True)
        by_fam: dict[str, list[tuple[str, str, str]]] = {}
        for i, row in enumerate(out_rows):
            if row["stage1_status"] == "PASS_AUTHENTIC_MTDNA" and row["pred_species"] == "UNASSIGNED" and row["pred_family"] not in ("UNASSIGNED", "FILTERED_ARTEFACT"):
                by_fam.setdefault(row["pred_family"], []).append((row["query_id"], row["pred_genus"], q_seqs[i]))
        for fam, items in sorted(by_fam.items()):
            fa_path = args.export_dark_taxa_dir / f"{fam}_authenticated_dark_taxa.fasta"
            with fa_path.open("w", encoding="utf-8") as fh:
                for qid, pgen, seq in items:
                    fh.write(f">{qid} family={fam} conformal_genus={pgen}\n{seq}\n")
                    n_dark_exported += 1

    dt = time.perf_counter() - t0
    n_pass = sum(r["stage1_status"] == "PASS_AUTHENTIC_MTDNA" for r in out_rows)
    print(
        f"[CodonConformal-COI] Processed {len(out_rows)} queries (profile={cal_col}, alpha={args.alpha}, prior_shift={args.prior_shift}) "
        f"in {dt:.1f}s | Stage-1 Passed={n_pass}/{len(out_rows)} | Saved -> {args.output}"
        + (f" | Tree-ready dark-taxa exported={n_dark_exported} -> {args.export_dark_taxa_dir}" if args.export_dark_taxa_dir else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
