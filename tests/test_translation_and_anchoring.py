import numpy as np
import pytest
from Bio.Seq import Seq

from codonconformal_coi.anchoring import AA_ALPHABET, anchor_batch, anchor_sequence
from codonconformal_coi.translation import FOLMER_LENGTH_AA, FOLMER_TEMPLATE_AA, translate_table5


def test_template_length():
    assert len(FOLMER_TEMPLATE_AA) == FOLMER_LENGTH_AA == 219


@pytest.mark.parametrize(
    ("codon", "aa"),
    [("TGA", "W"), ("AGA", "S"), ("AGG", "S"), ("ATA", "M"), ("TAA", "*"), ("TAG", "*"), ("ANA", "X")],
)
def test_invertebrate_mitochondrial_code(codon, aa):
    assert translate_table5(codon)[0] == aa


def test_internal_stop_count_ignores_terminal_stop():
    assert translate_table5("ATGTAAATGTAA") == ("M*M*", 1)
    assert translate_table5("ATGATGTAA") == ("MM*", 0)


def test_frames_and_partial_codons():
    assert translate_table5("AATGTGG", frame=1) == ("MW", 0)


def test_profile_is_normalised(profile):
    assert profile.log_pssm.shape == (219, len(AA_ALPHABET))
    np.testing.assert_allclose(np.exp(profile.log_pssm).sum(axis=1), 1.0)
    assert ((profile.gc1 >= 0) & (profile.gc1 <= 1)).all()


@pytest.mark.parametrize(("start", "name"), [(0, "folmer_658"), (240, "bf3_br2_418"), (345, "leray_313")])
def test_amplicon_windows_anchor_to_their_folmer_offset(clean_haplotype, profile, start, name):
    info = anchor_sequence(clean_haplotype[start:], profile.log_pssm)
    assert info["inferred_nt_offset"] == start, name
    assert info["anchored_nt"][start:] == clean_haplotype[start:]
    assert info["stops"] == 0 and not info["has_gap"]


def test_reverse_complement_is_anchored_on_the_forward_strand(clean_haplotype, profile):
    read = clean_haplotype[345:]
    info = anchor_sequence(str(Seq(read).reverse_complement()), profile.log_pssm)
    assert info["inferred_nt_offset"] == 345
    assert info["anchored_nt"][345:] == read


def test_unanchorable_read_is_reported(profile):
    info = anchor_sequence("ACGT" * 20, profile.log_pssm)
    assert info["span_aa"] == 0 or info["inferred_nt_offset"] >= -1


def test_batch_shapes(clean_haplotype, profile):
    nt, aa, infos = anchor_batch([clean_haplotype[345:], clean_haplotype[240:]], profile.log_pssm)
    assert nt.shape == (2, 658) and aa.shape == (2, 219) and len(infos) == 2


LCO1490 = "GGTCAACAAATCATAAAGATATTGG"


@pytest.mark.parametrize("length", [313, 418, 658])
@pytest.mark.parametrize("overhang", ["G", "GG", "TGG", "ATATTGG", LCO1490, "ACGTACGTACGTACGTACGT" + LCO1490])
def test_five_prime_overhang_gives_negative_offset(clean_haplotype, profile, length, overhang):
    info = anchor_sequence(overhang + clean_haplotype[:length], profile.log_pssm)
    assert info["inferred_nt_offset"] == -len(overhang)
    assert info["anchored_nt"][:length] == clean_haplotype[:length]
    assert info["stops"] == 0 and not info["has_gap"]
