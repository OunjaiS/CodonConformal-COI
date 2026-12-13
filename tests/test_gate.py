import pytest

from codonconformal_coi import gate


def _insert_in_frame_stop(folmer_seq: str, codon_index: int) -> str:
    # Folmer reading frame is frame 1 (codon k starts at 1 + 3k).
    pos = 1 + 3 * codon_index
    return folmer_seq[:pos] + "TAA" + folmer_seq[pos + 3 :]


def test_intact_window_passes_frame_check(clean_haplotype):
    assert not gate.has_stop_or_frameshift(clean_haplotype[345:])


def test_in_frame_stop_is_rejected(clean_haplotype):
    assert gate.has_stop_or_frameshift(_insert_in_frame_stop(clean_haplotype, 150)[345:])


def test_single_base_deletion_is_rejected(clean_haplotype):
    read = clean_haplotype[345:500] + clean_haplotype[501:]
    assert gate.has_stop_or_frameshift(read)


def test_short_read_is_rejected():
    assert gate.has_stop_or_frameshift("ACGT" * 40)


def test_numt_score_of_reference_haplotype_is_finite(clean_haplotype, profile):
    frame_fail, score, info = gate.numt_score(clean_haplotype[345:], profile)
    assert not frame_fail
    assert 0.0 < score < gate.REJECTED_SCORE
    assert info["inferred_nt_offset"] == 345


def test_gc_weight_scales_only_the_gc_term(clean_haplotype, profile):
    read = clean_haplotype[345:]
    _, aa_only, _ = gate.numt_score(read, profile, gc_weight=0.0)
    _, default, _ = gate.numt_score(read, profile)
    _, doubled, _ = gate.numt_score(read, profile, gc_weight=2 * gate.GC_WEIGHT)
    assert 0.0 < aa_only <= default <= doubled
    assert doubled - default == pytest.approx(default - aa_only)


def test_frame_failure_gets_rejected_score(clean_haplotype, profile):
    frame_fail, score, _ = gate.numt_score(_insert_in_frame_stop(clean_haplotype, 150)[345:], profile)
    assert frame_fail and score == gate.REJECTED_SCORE


@pytest.mark.parametrize(
    ("frame_fail", "chimera", "score", "expected"),
    [
        (True, True, 99.0, gate.STATUS_OBVIOUS_NUMT),
        (False, True, 99.0, gate.STATUS_CHIMERA),
        (False, False, 1.1, gate.STATUS_CRYPTIC_NUMT),
        (False, False, 1.0, gate.STATUS_PASS),
    ],
)
def test_gate_decision_order(frame_fail, chimera, score, expected):
    assert gate.gate_status(frame_fail, chimera, score, threshold=1.0) == expected
