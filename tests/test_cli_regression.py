"""End-to-end regression: the CLI must reproduce the recorded demo output exactly."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from codonconformal_coi.cli import main

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo_queries.fasta"
EXPECTED = ROOT / "tests" / "data"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("vsearch") is None, reason="vsearch not installed"),
]


@pytest.mark.parametrize(
    ("flags", "expected"), [([], "demo_expected.tsv"), (["--prior-shift"], "demo_expected_prior_shift.tsv")]
)
def test_demo_output_is_unchanged(tmp_path, monkeypatch, flags, expected):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "out.tsv"
    dark = tmp_path / "dark"
    assert main(["--query", str(DEMO), "-o", str(out), "--export-dark-taxa-dir", str(dark), *flags]) == 0
    assert out.read_text() == (EXPECTED / expected).read_text()

    results = pd.read_csv(out, sep="\t")
    n_dark = sum(text.count(">") for text in (p.read_text() for p in dark.glob("*.fasta")))
    expected_dark = (
        (results["stage1_status"] == "PASS_AUTHENTIC_MTDNA")
        & (results["pred_species"] == "UNASSIGNED")
        & ~results["pred_family"].isin(["UNASSIGNED", "FILTERED_ARTEFACT"])
    ).sum()
    assert n_dark == expected_dark


def test_new_options_run_and_default_gc_weight_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    default = pd.read_csv(EXPECTED / "demo_expected.tsv", sep="\t")
    for flags in (["--numt-gc-weight", "3.0"], ["--numt-gc-weight", "0", "--cross-fit"]):
        out = tmp_path / "out.tsv"
        assert main(["--query", str(DEMO), "-o", str(out), *flags]) == 0
        results = pd.read_csv(out, sep="\t")
        assert list(results.columns) == list(default.columns) and len(results) == len(default)
        if flags[1] == "3.0":
            assert out.read_text() == (EXPECTED / "demo_expected.tsv").read_text()
        else:
            assert (results["s_numt_score"] <= default["s_numt_score"] + 1e-4).all()


def test_missing_query_file_is_a_clean_error(tmp_path, capsys):
    assert main(["--query", str(tmp_path / "missing.fasta"), "-o", str(tmp_path / "o.tsv")]) == 2
    assert "not found" in capsys.readouterr().err


def test_gc_weight_must_not_be_negative(tmp_path):
    with pytest.raises(SystemExit):
        main(["--query", str(DEMO), "-o", str(tmp_path / "o.tsv"), "--numt-gc-weight", "-1"])


def test_alpha_must_be_a_probability(tmp_path):
    with pytest.raises(SystemExit):
        main(["--query", str(DEMO), "-o", str(tmp_path / "o.tsv"), "--alpha", "5"])
