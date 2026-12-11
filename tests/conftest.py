from pathlib import Path

import pandas as pd
import pytest

from codonconformal_coi.anchoring import fit_reference_profile

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "processed" / "coleoptera_coi_benchmark_v1.parquet"


@pytest.fixture(scope="session")
def benchmark() -> pd.DataFrame:
    if not BENCHMARK.exists():
        pytest.skip(f"benchmark table not found: {BENCHMARK}")
    return pd.read_parquet(BENCHMARK)


@pytest.fixture(scope="session")
def reference(benchmark: pd.DataFrame) -> pd.DataFrame:
    return benchmark[benchmark["split_global"] == "ref_train"].reset_index(drop=True)


@pytest.fixture(scope="session")
def profile(reference: pd.DataFrame):
    return fit_reference_profile(reference)


@pytest.fixture(scope="session")
def clean_haplotype(reference: pd.DataFrame) -> str:
    """A reference Folmer haplotype without ambiguous bases."""
    for seq in reference["folmer_658"]:
        if set(seq) <= set("ACGT"):
            return seq
    raise AssertionError("no unambiguous reference haplotype")
