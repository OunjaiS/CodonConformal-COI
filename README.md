# CodonConformal-COI

[![CI](https://github.com/OunjaiS/CodonConformal-COI/actions/workflows/ci.yml/badge.svg)](https://github.com/OunjaiS/CodonConformal-COI/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/OunjaiS/CodonConformal-COI)](https://github.com/OunjaiS/CodonConformal-COI/releases/tag/v1.0.0)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25079078-blue.svg)](https://doi.org/10.5281/zenodo.25079078)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11--3.13-3776AB.svg)](pyproject.toml)
[![Interactive guide](https://img.shields.io/badge/Interactive%20guide-EN%20%7C%20TH-0d9488.svg)](https://codonconformal-coi.pages.dev/)

**Short-Amplicon Beetle Metabarcoding: Codon-Aware Anchoring, Risk-Calibrated Assignment, and Nuclear Pseudogene Screening**

**Author:** Sarawut Ounjai, PhD ([ORCID: 0000-0002-9961-8825](https://orcid.org/0000-0002-9961-8825) • `ounjai.sa@gmail.com`)  
**License:** MIT  
**Interactive guide (English / Thai):** <https://codonconformal-coi.pages.dev/> — plain-language explainer with interactive labs and annotated figures

---

## Overview

`CodonConformal-COI` is a codon-explicit, non-neural Python framework for Coleoptera mitochondrial `COI-5P` DNA barcoding and short-amplicon metabarcoding (`Leray 313 bp`, `BF3/BR2 418 bp`, `Folmer 658 bp`, and heterogeneous primer-trimmed mini-barcodes `>= 250 bp`):

1. **Blind 219-Site `COX1` Amino-Acid PSSM Coordinate Anchoring:** Recovers 0-based Folmer nucleotide coordinates without primer metadata (`327/327` exact 0-bp concordance with full Smith–Waterman protein alignment on deposited, ORF-passing wet-lab mini-barcodes; up to 45 bp of residual 5′ primer tolerated; `100.0%` on canonical `313/418/658 bp` slices), resolving coordinate mismatch when internal fragments of mixed or unknown primer windows are queried against full-length `658 bp` references.
2. **Pre-Phylogenetic Artefact Gate:** Combines Invertebrate Mitochondrial Code (`Table 5`) open-reading-frame screening, `VSEARCH UCHIME-ref` chimera filtering, and an unsupervised 219-site `COX1` PSSM + `GC1/GC2` score calibrated on mitochondrial calibration haplotypes (`96.2%` quantile) to screen cryptic in-frame nuclear pseudogenes (NUMTs) upstream of multi-sample read-abundance filters (`metaMATE` / `MRCT`). The gate rejects about half of authentic Coccinellidae haplotypes; for such clades a `coil` profile score calibrated at the same quantile performed as well without that loss (manuscript Section 3.9, `experiments/run_v12_coil_baseline.py`).
3. **Beta-Posterior Target-FDR Calibration & Heuristic Saerens–EM Label-Shift Weighting:** Targets a user-specified False Discovery Rate (`alpha`, default `5%`, `1 - delta = 0.85`) top-down across `Family -> Genus -> Species` using singleton-safe sister-taxon codon margins fused with congeneric 8-mer profiles, with optional unlabeled Saerens–EM weighting under biogeographic novelty shift.
4. **Tree-Independent at Runtime, Tree-Ready Downstream (`--export-dark-taxa-dir`):** Exports authenticated dark-taxa haplotypes (abstained conservatively at Species or Genus) into family-partitioned FASTA files ready for downstream phylogenetic placement onto curated multi-gene Coleoptera mitogenome backbones (e.g., `EPA-ng` / `IQ-TREE`).

---

## Installation (macOS, Linux, Windows WSL)

Requires Python 3.11-3.13, [`uv`](https://docs.astral.sh/uv/) and `vsearch` on `PATH` (`brew install vsearch` or `conda install -c bioconda vsearch`).

```bash
uv sync                      # the codonconformal-coi package and command
uv sync --extra experiments  # + figure and data-harvesting dependencies
uv sync --extra ml           # + BarcodeBERT / Coord-LoRA comparisons (PyTorch)
```

## Usage

```bash
uv run codonconformal-coi \
  --query examples/demo_queries.fasta \
  --alpha 0.05 \
  --prior-shift \
  --export-dark-taxa-dir outputs/demo_dark_taxa_by_family \
  -o outputs/demo_predictions.tsv
```

The reference and calibration records are read from `data/processed/coleoptera_coi_benchmark_v1.parquet` (change with `--reference`). Each query gets a Stage-1 status (`PASS_AUTHENTIC_MTDNA`, `REJECT_OBVIOUS_NUMT_OR_FRAMESHIFT`, `REJECT_PCR_CHIMERA` or `REJECT_CRYPTIC_NUMT_BIOPHYSICAL`), its inferred Folmer offset, and Family, Genus and Species labels with calibrated probabilities; ranks that do not reach the threshold for the target FDR are `UNASSIGNED`. `--prior-shift` enables the heuristic label-shift re-weighting for surveys with many unseen taxa. `--cross-fit` sets the FDR thresholds on genus-grouped 5-fold out-of-fold calibration probabilities, which removed the Genus FDR excess of in-sample calibration in the manuscript (Section 3.9, Table S10); the default keeps the in-sample procedure of the published tables. The FDR target is met approximately, not guaranteed (see the manuscript, Sections 2.5 and 4.4). The NUMT score is calibrated on pooled Coleoptera mtDNA and rejects about half of authentic Coccinellidae (ladybird) haplotypes, so `REJECT_CRYPTIC_NUMT_BIOPHYSICAL` calls in that family, and in other clades whose mtDNA composition departs from the beetle average, should not be trusted without clade-specific calibration (manuscript Section 3.6). `--numt-gc-weight 0` drops the GC1/GC2 term: in the manuscript this kept cryptic-NUMT recall and cut Coccinellidae rejection to 7.7%-19.2%, at 89.3% instead of 92.4% wet-lab retention (Section 3.9, Table S14). In NUMT hosts whose own mtDNA the gate keeps, it flagged only 11%-23% of cryptic in-frame NUMTs, so a `PASS` does not rule out a NUMT. Run `uv run codonconformal-coi --help` for all options.

From Python:

```python
from codonconformal_coi import ClassifierSettings, ReferenceData, classify

data = ReferenceData.from_parquet("data/processed/coleoptera_coi_benchmark_v1.parquet")
results, profile = classify(ids, sequences, data, ClassifierSettings(alpha=0.05))
```

## Tests

```bash
uv sync --extra ml --group dev
uv run pytest            # 61 tests, about 3 minutes; -m "not slow" for the fast unit tests only
uv run ruff check src tests
```

`tests/test_cli_regression.py` checks the command against recorded demo output, and `tests/test_equivalence_with_experiments.py` checks that every stage of the package (anchoring, features, 8-mer profile, calibration and assignment) reproduces the code that generated the manuscript results exactly.

## Repository Layout

| Path | Contents |
|---|---|
| `src/codonconformal_coi/` | The package: `translation`, `anchoring`, `gate` (Stage-1 artefact gate), `features`, `kmer` (8-mer naive Bayes), `calibration`, `pipeline`, `cli` |
| `tests/` | Unit, regression and equivalence tests |
| `experiments/` | Research code that produced the manuscript's results, kept as run (see `experiments/README.md`); `experiments/archive/` holds superseded development scripts |
| `data/processed/` | Frozen benchmark, NUMT catalogues and Protocol D tables (SHA-256 checksums in the manuscript) |
| `outputs/tables/`, `outputs/figures/` | Result tables and Figures 1-7 |

## Reproducing the Manuscript Results

Run from the repository root after `uv sync --extra experiments --extra ml`, in this order (later steps read earlier outputs). The full chain takes about 45 minutes on an 8-core Apple M1. SINTAX baseline rows vary slightly between runs because `vsearch --sintax` is not seeded; see `experiments/README.md` for this and other re-running notes.

| Step | Command | Writes |
|---|---|---|
| Protocols A-C, ablation, 10,000-replicate cluster bootstrap | `uv run python experiments/run_v4_protocols_abc.py` | `outputs/tables/V3_*` |
| Protocol D (wet-lab amplicons, PCR NUMTs) | `uv run python experiments/run_v4_protocol_d.py` | `outputs/tables/V4_*` |
| Five-seed re-split audit and sensitivity sweep | `uv run python experiments/run_v5_resplit_and_sensitivity.py && uv run python experiments/run_v6_audit_summaries.py` | `outputs/tables/V5_*`, `V6_*` |
| Window-matched BarcodeBERT control (Table S7) | `uv run python experiments/run_v7_window_matched_control.py` | `outputs/tables/V7_*` |
| NUMT window-construction audit (Table S3) | `uv run python experiments/run_v8_numt_window_audit.py` | `outputs/tables/V8_*` |
| NUMT lineage audit (Section 3.6, Table 5 note) | `uv run python experiments/run_v9_numt_lineage_audit.py` | `outputs/tables/V9_*` |
| NUMT own-species control (Section 3.6, Table S2) | `uv run python experiments/run_v10_numt_own_species_control.py` | `outputs/tables/V10_*` |
| Cross-fitted calibration audit (Section 3.9, Table S10) | `uv run python experiments/run_v11_crossfit_calibration_audit.py` | `outputs/tables/V11_*` |
| `coil` baseline (Section 3.9, Table S13; needs R, see `experiments/README.md`) | `uv run python experiments/run_v12_coil_baseline.py` | `outputs/tables/V12_*` |
| Paired bootstrap of AURC differences (Sections 3.4, 3.9) | `uv run python experiments/run_v13_aurc_bootstrap.py` | `outputs/tables/V13_*` |
| Sequence-label conflict scan (Section 3.9, Table S12) | `uv run python experiments/run_v14_label_error_scan.py` | `outputs/tables/V14_*` |
| Learn-Then-Test versus Beta-posterior thresholds (Section 3.9, Table S11) | `uv run python experiments/run_v16_ltt_threshold_comparison.py` | `outputs/tables/V16_*` |
| Coccinellidae gate-score decomposition and GC-term ablation (Section 3.9, Table S14) | `uv run python experiments/run_v15_coccinellidae_score_decomposition.py` | `outputs/tables/V15_*` |
| Figures 1-7 | `uv run python experiments/make_figures.py` | `outputs/figures/` |

## Licences and Data Provenance

* Code (`src/`, `experiments/`, `tests/`, `configs/`, `examples/`): MIT License (`LICENSE`).
* Derived data tables, result tables and figures (`data/`, `outputs/`): Creative Commons Attribution 4.0 International (CC BY 4.0). All sequences are public NCBI Nucleotide, RefSeq and Datasets Assembly records (accessions are stored in the Parquet files) and remain subject to NCBI's data usage policies.
* `checkpoints/` holds LoRA adapter weights fine-tuned from `bioscan-ml/BarcodeBERT`; the base model is downloaded separately from Hugging Face under its own licence.

## Citation

See `CITATION.cff` (Zenodo archive: https://doi.org/10.5281/zenodo.25079078).
