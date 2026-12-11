# Experiments

The scripts here produced the results reported in the manuscript. They are kept as they were run, so that every
reported number can be traced to the code that computed it; only file names and import paths were changed when the
repository was reorganised (2026-12-11). Production use goes through the `codonconformal_coi` package in `src/`,
which `tests/test_equivalence_with_experiments.py` checks against this code.

| Script | Role |
|---|---|
| `build_benchmark_dataset.py` | Harvests NCBI records and builds the benchmark splits (`data/processed/`) |
| `expand_chromosome_numts.py` | Mines chromosomal NUMTs from the 52 genome assemblies |
| `fetch_wetlab_external_validation.py` | Collects the Protocol D wet-lab amplicons and PCR NUMTs |
| `run_v3_benchmark.py` | Core functions (anchoring, features, calibration) and the V3 benchmark |
| `run_v3b_calibration_and_numt_cleanup.py` | 8-mer fusion calibrator; cleaning of the 52-genome NUMT catalogue |
| `run_v4_protocols_abc.py` | Protocols A-C, ablation A1-A6, bootstrap CIs (final `V3_*` tables) |
| `run_v4_protocol_d.py` | Protocol D |
| `run_v5_resplit_and_sensitivity.py`, `run_v6_audit_summaries.py` | Five-seed re-split audit, sensitivity sweep, dataset manifest |
| `run_v7_window_matched_control.py` | Window-matched BarcodeBERT control (Table S7) |
| `run_v8_numt_window_audit.py` | Protocol C NUMT window-construction audit: terminal slices vs. Folmer-coordinate cuts and paired full-span loci (Table S3) |
| `train_coord_anchored_lora.py` | Coord-LoRA fine-tuning of BarcodeBERT |
| `make_figures.py` | Figures 1-7 |
| `lib/` | Data, baseline and evaluation modules used by the scripts |
| `archive/` | Superseded development scripts (milestones 2-4, V2), not needed to reproduce the manuscript |

The NCBI harvesting scripts use `lib/data/ncbi_eutils.py` (optional environment variables `NCBI_API_KEY`, `NCBI_EMAIL`).
They query live databases and may return different records from the frozen snapshot; all analyses start from the frozen
files in `data/processed/`.

## Re-running notes (checked 2026-12-11)

* A full re-run of `run_v4_protocols_abc.py` -> `make_figures.py` in a clean copy reproduced every result table
  exactly (apart from timing columns), with two exceptions:
  * SINTAX baselines: `vsearch --sintax` draws random bootstrap subsamples and no seed was fixed, so SINTAX rows
    vary between runs (H-score by at most 0.6 points in Protocol A and 5.1 points in Protocols B and D). The frozen
    SINTAX rows are kept in `outputs/tables/`. All other methods are deterministic.
  * `run_v4_protocols_abc.py` copies the BarcodeBERT/Coord-LoRA ablation rows (A5-A6) from the table written by
    `run_v3_benchmark.py`. Run it once after `run_v3_benchmark.py` and `run_v3b_calibration_and_numt_cleanup.py`; run on
    its own output it drops those rows.
* Figures 1-7 regenerate pixel-identical from the frozen tables in `outputs/tables/`.
* Coordinate corrections (2026-12-11): the anchoring search now tests query starts up to 15 codons upstream of the Folmer
  region for reads of at most 657 bp, and the Protocol D Smith-Waterman comparison keeps IUPAC ambiguity codes. The whole
  chain (`run_v3_benchmark.py` -> `run_v8_numt_window_audit.py`) was then re-run. Protocol A-C accuracy values did not
  change except SINTAX; Protocol D rows and all timing columns in `outputs/tables/` come from this re-run.
