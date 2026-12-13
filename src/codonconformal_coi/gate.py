"""Stage-1 artefact gate: open-reading-frame check, UCHIME-ref chimeras and the PSSM/GC1-GC2 NUMT score."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Seq import Seq

from .anchoring import AA_TO_IDX, IUPAC_NT, ReferenceProfile, anchor_sequence
from .translation import FOLMER_TEMPLATE_AA, PROTEIN_ALIGNER, translate_table5

#: Weight of the GC1/GC2 deviation term in the NUMT score (manuscript Eq. 3). 0 gives the amino-acid-only
#: score, which keeps cryptic-NUMT recall with far fewer Coccinellidae losses (manuscript Section 3.9).
GC_WEIGHT = 3.0
#: Quantile of NUMT scores on mitochondrial calibration haplotypes used as the rejection threshold.
NUMT_QUANTILE = 0.962
#: Score assigned to reads that fail the reading-frame checks (always above any calibrated threshold).
REJECTED_SCORE = 50.0

STATUS_PASS = "PASS_AUTHENTIC_MTDNA"
STATUS_OBVIOUS_NUMT = "REJECT_OBVIOUS_NUMT_OR_FRAMESHIFT"
STATUS_CHIMERA = "REJECT_PCR_CHIMERA"
STATUS_CRYPTIC_NUMT = "REJECT_CRYPTIC_NUMT_BIOPHYSICAL"


def has_stop_or_frameshift(raw_seq: str) -> bool:
    """True if the best template alignment over six frames has an internal stop or an indel (or none fits)."""
    clean = "".join(c for c in raw_seq.upper() if c in IUPAC_NT)
    if len(clean) < 180:
        return True
    best = None
    for s_cand in (clean, str(Seq(clean).reverse_complement())):
        for frame in (0, 1, 2):
            prot, stops = translate_table5(s_cand, frame=frame)
            if len(prot) < 60:
                continue
            aln = PROTEIN_ALIGNER.align(FOLMER_TEMPLATE_AA, prot)[0]
            tb, qb = aln.aligned
            if not len(tb):
                continue
            ts, te = int(tb[0][0]), int(tb[-1][1])
            qs, qe = int(qb[0][0]), int(qb[-1][1])
            span = te - ts
            if span < 55:
                continue
            has_gap = (qe - qs) != span or len(tb) > 1
            score = float(aln.score) - 25.0 * stops - (15.0 if has_gap else 0.0)
            if best is None or score > best[0]:
                best = (score, stops, has_gap)
    if best is None:
        return True
    return bool(best[1] > 0 or best[2])


def numt_score(raw_seq: str, profile: ReferenceProfile, gc_weight: float = GC_WEIGHT) -> tuple[bool, float, dict]:
    """Score a read for nuclear-pseudogene signal (manuscript Eq. 3).

    Returns ``(frame_fail, score, anchor_info)``. ``frame_fail`` is True when the read has a stop
    codon, a frameshift or too short an anchored span; such reads get ``REJECTED_SCORE``. Otherwise
    the score is the mean PSSM negative log-likelihood plus ``gc_weight`` (default ``GC_WEIGHT``) times
    the absolute GC1 and GC2 deviations from the reference site means over the anchored span.
    """
    frame_fail = has_stop_or_frameshift(raw_seq)
    info = anchor_sequence(raw_seq, profile.log_pssm)
    span = int(info["span_aa"])
    if frame_fail or info["stops"] > 0 or info["has_gap"] or span < 60:
        return True, REJECTED_SCORE, info
    ts = int(info["ts"])
    aa_sub = info["anchored_aa"][ts : ts + span]
    nt_pos = 1 + 3 * ts
    nt_sub = info["anchored_nt"][nt_pos : nt_pos + 3 * span]
    if len(nt_sub) < 3 * span:
        return True, REJECTED_SCORE, info
    log_pssm = profile.log_pssm
    nll = sum(-log_pssm[ts + k, AA_TO_IDX.get(a, AA_TO_IDX["X"])] for k, a in enumerate(aa_sub)) / span
    obs_gc1 = sum(c in "GC" for c in nt_sub[0::3]) / span
    obs_gc2 = sum(c in "GC" for c in nt_sub[1::3]) / span
    gc12_dev = abs(obs_gc1 - float(profile.gc1[ts : ts + span].mean())) + abs(
        obs_gc2 - float(profile.gc2[ts : ts + span].mean())
    )
    return False, float(nll + gc_weight * gc12_dev), info


def calibrate_numt_threshold(
    calibration_seqs: list[str],
    profile: ReferenceProfile,
    quantile: float = NUMT_QUANTILE,
    gc_weight: float = GC_WEIGHT,
) -> float:
    """NUMT-score threshold: the ``quantile`` of scores on (mitochondrial) calibration haplotypes."""
    return float(np.quantile([numt_score(s, profile, gc_weight)[1] for s in calibration_seqs], quantile))


def require_vsearch() -> str:
    path = shutil.which("vsearch")
    if path is None:
        raise RuntimeError(
            "vsearch was not found on PATH; install it (e.g. `conda install -c bioconda vsearch` "
            "or `brew install vsearch`) to run UCHIME-ref chimera screening."
        )
    return path


def run_uchime_ref(
    ref_df: pd.DataFrame,
    query_seqs: list[str],
    ref_seq_col: str = "folmer_658",
    threads: int = 8,
) -> pd.DataFrame:
    """Run ``vsearch --uchime_ref`` against the references; returns ``uchime_score`` and ``uchime_flag`` per query."""
    vsearch = require_vsearch()
    with tempfile.TemporaryDirectory(prefix="vsearch_uchime_") as tmp:
        tmpdir = Path(tmp)
        ref_fa = tmpdir / "ref.fa"
        qry_fa = tmpdir / "qry.fa"
        out_tsv = tmpdir / "uchime.tsv"

        with open(ref_fa, "w", encoding="utf-8") as fr:
            for r in ref_df.itertuples():
                fr.write(f">{r.accession}\n{getattr(r, ref_seq_col)}\n")
        with open(qry_fa, "w", encoding="utf-8") as fq:
            for i, s in enumerate(query_seqs):
                clean = "".join(c for c in s.upper() if c in "ACGTN")
                fq.write(f">Q{i}\n{clean if len(clean) >= 32 else ('A' * 64)}\n")

        subprocess.run(
            [
                vsearch,
                "--uchime_ref",
                str(qry_fa),
                "--db",
                str(ref_fa),
                "--uchimeout",
                str(out_tsv),
                "--strand",
                "plus",
                "--threads",
                str(threads),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        parsed: dict[int, tuple[float, bool]] = {}
        if out_tsv.exists():
            with open(out_tsv, encoding="utf-8") as fo:
                for line in fo:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) >= 18:
                        parsed[int(cols[1][1:])] = (float(cols[0]), cols[-1].strip() == "Y")

    return pd.DataFrame(
        [
            {"uchime_score": parsed.get(i, (0.0, False))[0], "uchime_flag": parsed.get(i, (0.0, False))[1]}
            for i in range(len(query_seqs))
        ]
    )


def gate_status(frame_fail: bool, is_chimera: bool, score: float, threshold: float) -> str:
    """Stage-1 decision for one read, in the order: reading frame, chimera, cryptic NUMT."""
    if frame_fail:
        return STATUS_OBVIOUS_NUMT
    if is_chimera:
        return STATUS_CHIMERA
    if score > threshold:
        return STATUS_CRYPTIC_NUMT
    return STATUS_PASS
