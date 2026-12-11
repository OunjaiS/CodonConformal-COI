"""Invertebrate mitochondrial (NCBI Table 5) translation and the COX1 Folmer-region template."""

from __future__ import annotations

from Bio.Align import PairwiseAligner
from Bio.Data import CodonTable

#: 219-residue Folmer-region COX1 protein of *Tribolium castaneum*, used as the anchoring template.
FOLMER_TEMPLATE_AA = (
    "TLYFIFGAWAGMVGTSLSILIRAELGHPGALIGDDQIYNVIVTAHAFIMIFFMVMPIMIG"
    "GFGNWLVPLMLGAPDMAFPRMNNMSFWLLPPSLTLLLVSSMVENGAGTGWTVYPPLSSGI"
    "AHGGASVDLAIFSLHLAGISSILGAVNFITTVINMRSTGISLDRMPLFVWSVVITALLLL"
    "LSLPVLAGAITMLLTDRNLNTSFFDPAGGGDPILYQHLF"
)
FOLMER_LENGTH_NT = 658
FOLMER_LENGTH_AA = 219

_TABLE5 = CodonTable.unambiguous_dna_by_id[5]
_FORWARD = _TABLE5.forward_table
_STOPS = frozenset(_TABLE5.stop_codons)


def make_protein_aligner() -> PairwiseAligner:
    """Local protein aligner used for frameshift checks against the Folmer template."""
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -2.0
    return aligner


PROTEIN_ALIGNER = make_protein_aligner()


def translate_table5(dna: str, frame: int = 0) -> tuple[str, int]:
    """Translate ``dna`` from reading ``frame`` (0, 1 or 2) with the invertebrate mitochondrial code.

    Codons containing ambiguous bases translate to ``X``. Returns the protein string and the number
    of internal stop codons (a single terminal stop is not counted).
    """
    sub = dna[frame:].upper()
    usable_len = (len(sub) // 3) * 3
    sub = sub[:usable_len]
    aa_chars: list[str] = []
    for i in range(0, usable_len, 3):
        codon = sub[i : i + 3]
        if codon in _FORWARD:
            aa_chars.append(_FORWARD[codon])
        elif codon in _STOPS:
            aa_chars.append("*")
        else:
            aa_chars.append("X")
    prot = "".join(aa_chars)
    internal_stops = prot[:-1].count("*") if prot.endswith("*") else prot.count("*")
    return prot, internal_stops
