# CypX Restart-Sampling Benchmark

This repository contains the workflow implementations, simulation inputs,
processed data, analysis scripts, source data, and representative structures
supporting the CypX restart-sampling benchmark.

## Repository batches

1. `01_workflows_and_simulation_inputs`
   - Four restart-selection workflows
   - Common GROMACS input files
   - System-specific topology and parameter files

2. `02_final_analysis_scripts`
   - Final scripts used to generate manuscript figures and statistics
   - Figure 5E is drawn by `make_figure5E_from_original_coverage.py`
   - The submitted local mouth/cover panel is drawn by
     `make_figure7B_all_exact_cells_local_rmsd_fullmouth.py`
   - `contact_pca_highdim_revision.py` refits the 7,413-feature contact PCA
     and repeats the cluster-coverage analysis at 50%, 70%, 80%, and 90%
     cumulative variance. It needs the original `contact_features.float32.mmap`,
     which is not in this repository because of its size.

3. `03_restart_selection_records`
   - Machine-readable restart-selection and run-summary records

4. `04_gating_coordinate_data`
   - Processed d_mouth and d_cover time series
   - Shared baseline landscape data

5. `05_contact_pca_data`
   - Contact-PCA scores, model, feature definitions, and coverage results

6. `06_figure_and_table_source_data`
   - Machine-readable source data for manuscript figures and tables

7. `07_representative_structures_and_caver`
   - Representative rare-state structures and selected CAVER outputs

## Excluded files

Raw `.trr` and `.xtc` trajectories, GROMACS runtime files, large temporary
arrays, CAVER working directories, caches, and obsolete backup files are not
included in this repository.

The processed data included here are intended to reproduce the reported
figures, coverage metrics, statistical analyses, and representative-state
selection.
