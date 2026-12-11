"""Blind Folmer-coordinate anchoring with a reference-derived 219-site COX1 amino-acid PSSM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from Bio.Seq import Seq

from .translation import FOLMER_LENGTH_AA, FOLMER_LENGTH_NT, FOLMER_TEMPLATE_AA, PROTEIN_ALIGNER, translate_table5

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY*X"
AA_TO_IDX = {c: i for i, c in enumerate(AA_ALPHABET)}
_AA_LUT = np.full(128, AA_TO_IDX["X"], dtype=np.int32)
for _ch, _idx in AA_TO_IDX.items():
    _AA_LUT[ord(_ch)] = _idx

IUPAC_NT = "ACGTRYSWKMBDHVN"

#: Scoring constants of the anchoring objective (manuscript Section 2.3).
STOP_PENALTY = 1.25
SPAN_TIE_BREAKER = 0.0015
MIN_CODONS = 60
#: Codons of 5' overhang (e.g. residual primer) searched in reads no longer than the Folmer region.
MAX_OVERHANG_CODONS = 15
#: Mean PSSM negative log-likelihood above which a stop-free hit is re-checked for frameshifts.
FRAMESHIFT_CHECK_NLL = 0.95


@dataclass(frozen=True)
class ReferenceProfile:
    """Site-wise COX1 amino-acid log-probabilities and GC1/GC2 frequencies of a reference set."""

    log_pssm: np.ndarray  # (219, 22)
    gc1: np.ndarray  # (219,)
    gc2: np.ndarray  # (219,)


def fit_reference_profile(ref_df: pd.DataFrame, seq_col: str = "folmer_658") -> ReferenceProfile:
    """Fit the 219-site PSSM (pseudocount 0.5) and site-wise GC1/GC2 on Folmer-anchored references."""
    pssm_counts = np.full((FOLMER_LENGTH_AA, len(AA_ALPHABET)), 0.5, dtype=np.float64)
    gc1_site = np.zeros(FOLMER_LENGTH_AA, dtype=np.float64)
    gc2_site = np.zeros(FOLMER_LENGTH_AA, dtype=np.float64)

    for s in ref_df[seq_col]:
        prot, _ = translate_table5(s, frame=1)
        for j, a in enumerate(prot[:FOLMER_LENGTH_AA]):
            pssm_counts[j, AA_TO_IDX.get(a, AA_TO_IDX["X"])] += 1.0
            gc1_site[j] += s[1 + 3 * j] in "GC"
            gc2_site[j] += s[2 + 3 * j] in "GC"

    log_pssm = np.log(pssm_counts / pssm_counts.sum(axis=1, keepdims=True))
    gc1_site /= max(1, len(ref_df))
    gc2_site /= max(1, len(ref_df))
    return ReferenceProfile(log_pssm=log_pssm, gc1=gc1_site, gc2=gc2_site)


def _clean(raw_seq: str) -> str:
    return "".join(c for c in raw_seq.upper() if c in IUPAC_NT)


def anchor_sequence(raw_seq: str, log_pssm: np.ndarray, min_codons: int = MIN_CODONS) -> dict:
    """Place an unaligned read on the 658-bp Folmer coordinate system.

    Scans both strands and three frames, sliding the translated read across all template codon
    starts, and keeps the placement with the best mean PSSM log-likelihood (penalised for internal
    stops). Returns the anchored nucleotide and amino-acid strings, the template codon start ``ts``,
    the overlap span in codons, the inferred 0-based Folmer nucleotide offset, the number of stops,
    a frameshift flag and the mean negative log-likelihood.
    """
    seq = _clean(raw_seq)
    best = None
    star_idx = AA_TO_IDX["*"]
    x_idx = AA_TO_IDX["X"]

    for s_cand in (seq, str(Seq(seq).reverse_complement())):
        for frame in (0, 1, 2):
            prot, _ = translate_table5(s_cand, frame=frame)
            n_aa = len(prot)
            if n_aa < min_codons:
                continue
            p_idx = _AA_LUT[np.frombuffer(prot.encode("ascii"), dtype=np.uint8)]
            valid_mask = p_idx != x_idx

            # Read starts inside the template (query codon start qs = 0).
            for ts in range(0, FOLMER_LENGTH_AA - min_codons + 1):
                span = min(n_aa, FOLMER_LENGTH_AA - ts)
                sub_p = p_idx[:span]
                sub_v = valid_mask[:span]
                if int(sub_v.sum()) < min_codons - 5:
                    continue
                mean_ll = float(log_pssm[np.arange(ts, ts + span), sub_p][sub_v].mean())
                n_stops = int((sub_p[:-1] == star_idx).sum()) if span > 1 else 0
                score = mean_ll - STOP_PENALTY * n_stops + SPAN_TIE_BREAKER * span
                if best is None or score > best[0]:
                    best = (score, mean_ll, s_cand, frame, prot, ts, 0, span, n_stops)

            # Read overhangs the 5' end of the template (ts = 0, qs > 0).
            max_qs = n_aa - min_codons
            if n_aa <= FOLMER_LENGTH_AA:
                max_qs = min(max_qs, MAX_OVERHANG_CODONS)
            for qs in range(1, max_qs + 1):
                span = min(FOLMER_LENGTH_AA, n_aa - qs)
                sub_p = p_idx[qs : qs + span]
                sub_v = valid_mask[qs : qs + span]
                if int(sub_v.sum()) < min_codons - 5:
                    continue
                mean_ll = float(log_pssm[np.arange(0, span), sub_p][sub_v].mean())
                n_stops = int((sub_p[:-1] == star_idx).sum()) if span > 1 else 0
                score = mean_ll - STOP_PENALTY * n_stops + SPAN_TIE_BREAKER * span
                if best is None or score > best[0]:
                    best = (score, mean_ll, s_cand, frame, prot, 0, qs, span, n_stops)

    if best is None:
        return {
            "anchored_nt": "N" * FOLMER_LENGTH_NT,
            "anchored_aa": "X" * FOLMER_LENGTH_AA,
            "ts": 0,
            "span_aa": 0,
            "inferred_nt_offset": -1,
            "stops": 1,
            "has_gap": True,
            "mean_nll": 10.0,
        }

    _, mean_ll, s_cand, frame, prot, ts, qs, span, n_stops = best
    offset = (1 + 3 * ts) - (frame + 3 * qs)

    if offset >= FOLMER_LENGTH_NT or (offset + len(s_cand)) <= 0:
        anchored_nt = "N" * FOLMER_LENGTH_NT
    elif offset >= 0:
        anchored_nt = (("N" * offset) + s_cand + ("N" * FOLMER_LENGTH_NT))[:FOLMER_LENGTH_NT]
    else:
        sub_s = s_cand[-offset : -offset + FOLMER_LENGTH_NT]
        anchored_nt = (sub_s + ("N" * FOLMER_LENGTH_NT))[:FOLMER_LENGTH_NT]

    anchored_aa, _ = translate_table5(anchored_nt, frame=1)
    anchored_aa = (anchored_aa + ("X" * FOLMER_LENGTH_AA))[:FOLMER_LENGTH_AA]

    mean_nll = -mean_ll
    has_gap = False
    if n_stops == 0 and mean_nll > FRAMESHIFT_CHECK_NLL:
        aln = PROTEIN_ALIGNER.align(FOLMER_TEMPLATE_AA, prot)[0]
        tb, qb = aln.aligned
        if len(tb) > 1 or (len(tb) == 1 and (int(qb[-1][1]) - int(qb[0][0])) != (int(tb[-1][1]) - int(tb[0][0]))):
            has_gap = True

    return {
        "anchored_nt": anchored_nt,
        "anchored_aa": anchored_aa,
        "ts": ts,
        "span_aa": span,
        "inferred_nt_offset": int(offset),
        "stops": int(n_stops),
        "has_gap": has_gap,
        "mean_nll": float(mean_nll),
    }


def anchor_batch(seqs: list[str], log_pssm: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Anchor many reads; returns (N, 658) nucleotide and (N, 219) amino-acid uint8 matrices and per-read info."""
    infos = [anchor_sequence(s, log_pssm) for s in seqs]
    nt_mat = np.array([np.frombuffer(d["anchored_nt"].encode("ascii"), dtype=np.uint8) for d in infos], dtype=np.uint8)
    aa_mat = np.array([np.frombuffer(d["anchored_aa"].encode("ascii"), dtype=np.uint8) for d in infos], dtype=np.uint8)
    return nt_mat, aa_mat, infos
