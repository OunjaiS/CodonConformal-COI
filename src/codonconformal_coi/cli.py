"""Command-line interface: ``codonconformal-coi --query reads.fasta -o results.tsv``."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from Bio import SeqIO

from . import __version__
from .calibration import DEFAULT_ALPHA, DEFAULT_CONF_LEVEL
from .gate import GC_WEIGHT, STATUS_PASS
from .pipeline import AMPLICON_PROFILES, ClassifierSettings, ReferenceData, classify, dark_taxa_by_family

DEFAULT_REFERENCE = Path("data/processed/coleoptera_coi_benchmark_v1.parquet")


def _probability(text: str) -> float:
    value = float(text)
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1 (exclusive), got {value}")
    return value


def _non_negative(text: str) -> float:
    value = float(text)
    if not value >= 0.0:
        raise argparse.ArgumentTypeError(f"must be 0 or greater, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="codonconformal-coi",
        description=(
            "Artefact screening (reading frame, UCHIME-ref chimeras, PSSM/GC1-GC2 NUMT score), blind Folmer "
            "anchoring and Family -> Genus -> Species assignment at a target false discovery rate for "
            "Coleoptera COI amplicons."
        ),
    )
    p.add_argument("--query", type=Path, required=True, help="Unaligned query COI reads in FASTA (>= 250 bp).")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output table (TSV).")
    p.add_argument(
        "--benchmark-parquet",
        "--reference",
        dest="reference",
        type=Path,
        default=DEFAULT_REFERENCE,
        help=f"Reference/calibration table with a 'split_global' column (default: {DEFAULT_REFERENCE}).",
    )
    p.add_argument(
        "--amplicon-profile",
        choices=("auto", *AMPLICON_PROFILES),
        default="auto",
        help="Calibration window; 'auto' chooses from the median query length.",
    )
    p.add_argument(
        "--alpha", type=_probability, default=DEFAULT_ALPHA, help="Target false discovery rate (default: 0.05)."
    )
    p.add_argument(
        "--conf-level",
        type=_probability,
        default=DEFAULT_CONF_LEVEL,
        help="Posterior quantile 1 - delta of the Beta upper-bound rule (default: 0.85).",
    )
    p.add_argument(
        "--prior-shift",
        action="store_true",
        help="Re-weight thresholds with Saerens-EM label-shift estimation, for surveys with many unseen taxa (heuristic).",
    )
    p.add_argument(
        "--numt-gc-weight",
        type=_non_negative,
        default=GC_WEIGHT,
        help=(
            f"Weight of the GC1/GC2 term of the NUMT score (default: {GC_WEIGHT}); 0 keeps only the amino-acid "
            "term, recommended for clades with low first- and second-position GC such as Coccinellidae."
        ),
    )
    p.add_argument(
        "--cross-fit",
        action="store_true",
        help="Set FDR thresholds on genus-grouped 5-fold out-of-fold calibration probabilities (less optimistic).",
    )
    p.add_argument(
        "--export-dark-taxa-dir",
        type=Path,
        default=None,
        help="Write reads that passed the gate but received no species call to one FASTA file per assigned family.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()

    for label, path in (("query FASTA", args.query), ("reference table", args.reference)):
        if not path.exists():
            print(f"codonconformal-coi: error: {label} not found: {path}", file=sys.stderr)
            return 2
    records = list(SeqIO.parse(str(args.query), "fasta"))
    if not records:
        print(f"codonconformal-coi: error: no FASTA records in {args.query}", file=sys.stderr)
        return 2
    ids = [r.id for r in records]
    seqs = [str(r.seq).upper().strip() for r in records]

    settings = ClassifierSettings(
        alpha=args.alpha,
        conf_level=args.conf_level,
        label_shift=args.prior_shift,
        profile=args.amplicon_profile,
        numt_gc_weight=args.numt_gc_weight,
        cross_fit=args.cross_fit,
    )
    results, profile = classify(ids, seqs, ReferenceData.from_parquet(args.reference), settings)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, sep="\t", index=False)

    n_exported = 0
    if args.export_dark_taxa_dir is not None:
        args.export_dark_taxa_dir.mkdir(parents=True, exist_ok=True)
        for family, items in dark_taxa_by_family(results, seqs).items():
            with (args.export_dark_taxa_dir / f"{family}_authenticated_dark_taxa.fasta").open(
                "w", encoding="utf-8"
            ) as fh:
                for qid, genus, seq in items:
                    fh.write(f">{qid} family={family} assigned_genus={genus}\n{seq}\n")
                    n_exported += 1

    n_pass = int((results["stage1_status"] == STATUS_PASS).sum())
    msg = (
        f"[codonconformal-coi] {len(results)} queries (profile={profile}, alpha={args.alpha}, "
        f"prior_shift={args.prior_shift}, numt_gc_weight={args.numt_gc_weight}, cross_fit={args.cross_fit}) in {time.perf_counter() - t0:.1f}s; passed gate {n_pass}/{len(results)}; "
        f"results -> {args.output}"
    )
    if args.export_dark_taxa_dir is not None:
        msg += f"; dark-taxa reads exported: {n_exported} -> {args.export_dark_taxa_dir}"
    print(msg, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
