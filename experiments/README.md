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
| `run_v9_numt_lineage_audit.py` | Protocol C lineage audit: gate rejection of authentic Coccinellidae mtDNA, and *Harmonia axyridis* NUMTs vs. its own NCBI mitogenomes (`data/external/`) |
| `run_v10_numt_own_species_control.py` | Protocol C own-species control: each NUMT host's own NCBI COI haplotypes (`data/external/numt_host_own_species_coi_ncbi.fasta`) scored by the gate; cryptic recall in hosts whose own mtDNA passes |
| `run_v11_crossfit_calibration_audit.py` | Protocol A cross-fitting audit: Eq. (8) thresholds chosen on genus-grouped 5-fold out-of-fold or split-half calibration probabilities (Table S10) |
| `run_v12_coil_baseline.py` | `coil` 1.2.4 profile-HMM baseline on Protocols C and D: default framing, `triple_translate`, and the profile score thresholded at the 96.2% calibration quantile (Table S13) |
| `run_v13_aurc_bootstrap.py` | Species-cluster paired bootstrap (10,000 replicates) of Genus and Species AURC differences between A4 and the BarcodeBERT hybrids A5 and A6 |
| `run_v14_label_error_scan.py` | Benchmark records whose Folmer-region sequence conflicts with their species or family label (Table S12); report only, no record removed |
| `run_v15_coccinellidae_score_decomposition.py` | Splits the frozen gate score of the 2,330 unseen mitochondrial test haplotypes into its amino-acid and GC1/GC2 terms, Coccinellidae vs. other families, and compares the frozen gate with the same gate without its GC1/GC2 term on Protocols C and D (Table S14); post-hoc, no parameter changed |
| `run_v16_ltt_threshold_comparison.py` | Protocol A: replaces the Eq. 8 Beta-posterior thresholds by Learn-Then-Test thresholds (binomial p-values, Bonferroni over the 601 candidates or fixed-sequence) with the same features and calibrator (Table S11); post-hoc, no parameter changed |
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
* NUMT lineage audit (2026-12-12): `run_v9_numt_lineage_audit.py` reproduces the published mitochondrial retention of the
  gate and shows that it rejects about half of authentic Coccinellidae haplotypes, so recall on *H. axyridis* NUMTs is a
  lineage effect. The `<94%` identity stratum was dropped from Table 5 and Figure 5: `pct_identity_mt` is identity to the
  closest BLAST query, which is the host species for only 12 of 39 hosts. No pipeline constant or threshold changed.
* Post-hoc audits (2026-12-12): `run_v11_crossfit_calibration_audit.py` first reproduces the published Table 2 rows
  (`in_sample`), then re-chooses thresholds on out-of-fold probabilities: Genus FDR falls to 3.0%-4.0% on all windows,
  Species FDR stays above 5% on Leray-313 and BF3/BR2-418. `run_v12_coil_baseline.py` needs R with `coil` 1.2.4, which
  was archived on CRAN; install it into a project-local library with
  `Rscript -e 'dir.create(".rlib"); install.packages(c("ape","aphid","seqinr"), lib=".rlib", repos="https://cloud.r-project.org"); install.packages("https://cran.r-project.org/src/contrib/Archive/coil/coil_1.2.4.tar.gz", lib=".rlib", repos=NULL, type="source")'`.
  Its coil scores are cached in `outputs/runs/v12_coil_scores.tsv`, so the tables rebuild without R; deleting the cache
  recomputes them (about 1 h on 8 cores). `run_v13_aurc_bootstrap.py` recomputes A4-A6 scores, asserts the published AURC
  and needs the `ml` extra and the BarcodeBERT weights. `run_v14_label_error_scan.py` flags 42 of 11,172 records; none is
  removed or relabelled.
* NUMT own-species control (2026-12-12): `run_v10_numt_own_species_control.py` scores 177 own-species COI haplotypes of
  29 NUMT hosts. Where the gate keeps all of a host's own haplotypes, cryptic recall is 11.1% / 16.7% / 22.6%
  (658 / 418 / 313 bp), below the 30.2%-35.6% outside *H. axyridis*. Re-fetch the NCBI records with `--fetch`.
* Coordinate corrections (2026-12-11): the anchoring search now tests query starts up to 15 codons upstream of the Folmer
  region for reads of at most 657 bp, and the Protocol D Smith-Waterman comparison keeps IUPAC ambiguity codes. The whole
  chain (`run_v3_benchmark.py` -> `run_v8_numt_window_audit.py`) was then re-run. Protocol A-C accuracy values did not
  change except SINTAX; Protocol D rows and all timing columns in `outputs/tables/` come from this re-run.
