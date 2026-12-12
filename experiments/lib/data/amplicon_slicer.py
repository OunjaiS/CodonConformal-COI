"""Canonical Folmer COI-5P coordinate anchoring, multi-amplicon slicing, and Table-5 ORF checks.

Anchors Coleoptera COI sequences (either full ~1,536 bp COX1 CDS from mitogenomes or
500-1,600 bp barcode records) onto the exact 658 bp Folmer coordinate system (LCO1490..HCO2198)
using conserved invertebrate mitochondrial (Genetic Code Table 5) amino-acid motif alignment.

Once anchored to 0..658:
  - folmer_658:  [0:658]   (658 bp; canonical LCO1490 / HCO2198)
  - bf3_br2_418: [240:658] (418 bp; Elbrecht et al. 2019 BF3 / BR2; offset 240, 240 % 4 == 0)
  - leray_313:   [345:658] (313 bp; Leray et al. 2013 mlCOIintF / jgHCO2198; offset 345, 345 % 4 == 1)
"""

from __future__ import annotations

from dataclasses import dataclass

from Bio.Align import PairwiseAligner
from Bio.Data import CodonTable
from Bio.Seq import Seq

TRIBOLIUM_FOLMER_219AA = (
    "TLYFIFGAWAGMVGTSLSILIRAELGHPGALIGDDQIYNVIVTAHAFIMIFFMVMPIMIG"
    "GFGNWLVPLMLGAPDMAFPRMNNMSFWLLPPSLTLLLVSSMVENGAGTGWTVYPPLSSGI"
    "AHGGASVDLAIFSLHLAGISSILGAVNFITTVINMRSTGISLDRMPLFVWSVVITALLLL"
    "LSLPVLAGAITMLLTDRNLNTSFFDPAGGGDPILYQHLF"
)

INVERT_MT_TABLE = CodonTable.unambiguous_dna_by_id[5]


@dataclass
class AmpliconSlices:
    """Extracted multi-length COI amplicons anchored to the 658 bp Folmer coordinate frame."""

    folmer_658: str
    bf3_br2_418: str
    leray_313: str
    aa_identity_to_template: float
    folmer_start_in_input: int
    folmer_end_in_input: int
    has_internal_stop: bool
    internal_ambiguous_count: int
    pad_5p: int
    pad_3p: int


def _make_protein_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -2.0
    return aligner


_ALIGNER = _make_protein_aligner()


def translate_table5_safe(dna: str, frame: int = 0) -> tuple[str, int]:
    """Translates DNA in reading `frame` (0, 1, or 2) under Invertebrate Mitochondrial Code (Table 5).

    Codons containing ambiguous bases (e.g. N, R, Y) translate to 'X'.
    Returns (protein_string, internal_stop_count).
    """
    sub = dna[frame:].upper()
    usable_len = (len(sub) // 3) * 3
    sub = sub[:usable_len]
    aa_chars: list[str] = []
    forward = INVERT_MT_TABLE.forward_table
    stops = set(INVERT_MT_TABLE.stop_codons)
    for i in range(0, usable_len, 3):
        codon = sub[i : i + 3]
        if codon in forward:
            aa_chars.append(forward[codon])
        elif codon in stops:
            aa_chars.append("*")
        else:
            aa_chars.append("X")
    prot = "".join(aa_chars)
    internal_stops = prot[:-1].count("*") if prot.endswith("*") else prot.count("*")
    return prot, internal_stops


def anchor_and_slice_folmer(
    raw_seq: str,
    min_aa_aligned: int = 205,
    max_pad_5p: int = 6,
    max_pad_3p: int = 2,
) -> AmpliconSlices | None:
    """Locates the canonical 658 bp Folmer region within `raw_seq` and slices 658 / 418 / 313 bp windows.

    Allows at most `max_pad_5p` (default 6 bp) primer-trimmed bases at the 5' LCO1490 boundary and
    at most `max_pad_3p` (default 2 bp) at the 3' HCO2198 boundary so slightly primer-trimmed Sanger
    barcodes (650-657 bp) are retained on exact Folmer coordinates while keeping internal BF3/BR2 (418 bp)
    and Leray (313 bp) windows virtually unpadded.
    """
    clean = "".join(ch for ch in raw_seq.upper() if ch in "ACGTRYSWKMBDHVN")
    if len(clean) < (658 - max_pad_5p - max_pad_3p):
        return None

    best: tuple[float, str, int, str, int, int] | None = None
    candidates = [("+", clean), ("-", str(Seq(clean).reverse_complement()))]

    for _, seq_str in candidates:
        for frame in (0, 1, 2):
            prot, _ = translate_table5_safe(seq_str, frame=frame)
            if len(prot) < min_aa_aligned:
                continue
            aln = _ALIGNER.align(TRIBOLIUM_FOLMER_219AA, prot)[0]
            t_blocks, q_blocks = aln.aligned
            if not len(t_blocks):
                continue
            t_start, t_end = int(t_blocks[0][0]), int(t_blocks[-1][1])
            q_start, q_end = int(q_blocks[0][0]), int(q_blocks[-1][1])
            aligned_span = t_end - t_start
            if aligned_span < min_aa_aligned:
                continue
            if (q_end - q_start) != aligned_span:
                continue
            score = float(aln.score)
            if best is None or score > best[0]:
                best = (score, seq_str, frame, prot, t_start, q_start)

    if best is None:
        return None

    _, seq_str, frame, _, t_start, q_start = best
    codon0_nt = frame + 3 * (q_start - t_start)
    folmer_start = codon0_nt - 1
    folmer_end = folmer_start + 658

    pad_5p = max(0, -folmer_start)
    pad_3p = max(0, folmer_end - len(seq_str))
    if pad_5p > max_pad_5p or pad_3p > max_pad_3p:
        return None

    core_start = max(0, folmer_start)
    core_end = min(len(seq_str), folmer_end)
    core_seq = seq_str[core_start:core_end]
    internal_ambig = sum(1 for c in core_seq if c not in "ACGT")

    folmer_658 = ("N" * pad_5p) + core_seq + ("N" * pad_3p)
    if len(folmer_658) != 658:
        return None

    folmer_aa, internal_stops = translate_table5_safe(folmer_658, frame=1)
    if len(folmer_aa) != 219:
        return None

    valid_codons = [(a, b) for a, b in zip(folmer_aa, TRIBOLIUM_FOLMER_219AA, strict=False) if a != "X"]
    if len(valid_codons) < 210:
        return None
    aa_identity = sum(a == b for a, b in valid_codons) / len(valid_codons)
    if aa_identity < 0.60:
        return None

    return AmpliconSlices(
        folmer_658=folmer_658,
        bf3_br2_418=folmer_658[240:658],
        leray_313=folmer_658[345:658],
        aa_identity_to_template=round(aa_identity, 4),
        folmer_start_in_input=folmer_start,
        folmer_end_in_input=folmer_end,
        has_internal_stop=(internal_stops > 0 or "*" in folmer_aa),
        internal_ambiguous_count=internal_ambig,
        pad_5p=pad_5p,
        pad_3p=pad_3p,
    )


def prefix_align_to_folmer_coordinate(amplicon_seq: str, folmer_offset_0based: int, total_len: int = 658) -> str:
    """Places an internal short amplicon onto its true 5' Folmer coordinate using 'N' prefix/suffix masking."""
    prefix = "N" * folmer_offset_0based
    rem = max(0, total_len - folmer_offset_0based - len(amplicon_seq))
    suffix = "N" * rem
    return (prefix + amplicon_seq.upper() + suffix)[:total_len]
