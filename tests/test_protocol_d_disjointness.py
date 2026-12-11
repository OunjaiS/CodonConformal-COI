"""Protocol D must not contain sequences that are part of a benchmark haplotype."""

from pathlib import Path

import pandas as pd
import pytest
from Bio.Seq import Seq

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
BENCHMARK = PROCESSED / "coleoptera_coi_benchmark_v1.parquet"
WETLAB = PROCESSED / "coleoptera_wetlab_external_validation_v4.parquet"


@pytest.mark.skipif(not (BENCHMARK.exists() and WETLAB.exists()), reason="processed datasets not available")
def test_protocol_d_is_disjoint_from_benchmark():
    bench, wetlab = pd.read_parquet(BENCHMARK), pd.read_parquet(WETLAB)
    haplotypes = "|".join(bench["folmer_658"])
    seq_col = next(c for c in ("sequence", "raw_sequence", "seq") if c in wetlab.columns)
    overlapping = [s for s in wetlab[seq_col] if s in haplotypes or str(Seq(s).reverse_complement()) in haplotypes]
    assert not overlapping
    assert not set(wetlab["accession"]) & set(bench["accession"])
