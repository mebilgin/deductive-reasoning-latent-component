# Reasoning Latent Factors

## Scientific Goal
This project analyzes the OpenNeuro ds003076 dataset ("Brain Correlates of Deductive Reasoning in Adults") to identify shared and task-specific latent neural components across Syllogisms and Transitive reasoning tasks.

## Pipeline Stages
1. **Data Preparation & QC**: Index dataset, QC fMRIPrep outputs, and clean event files.
2. **First-Level Analysis**: Baseline GLM and trial-wise conclusion-locked beta estimation (LSS).
3. **Beta Extraction**: Extract beta values for specific regions of interest (ROIs).
4. **Latent Modeling**: Fit Factor Analysis / probabilistic PCA as the primary models to extract latent neural components. Tucker decomposition is used as secondary convergent evidence, with optional Hidden Markov Modeling (HMM) for exploratory analysis.
5. **Behavioral Alignment**: Relate extracted latent neural factors to behavioral metrics.

## Expected Data Layout
The analysis uses the local p-noroimaging data checkout:
- `C:/Users/memre/OneDrive/Desktop/p-noroimaging/ds003076`: Raw BIDS dataset from OpenNeuro ds003076.
- `C:/Users/memre/OneDrive/Desktop/p-noroimaging/derivatives`: fMRIPrep outputs, including preprocessed BOLD, confounds, masks, and conclusion-locked event derivatives.
- `results/` and `data/derivatives/`: Project-generated tables, figures, cleaned events, GLM maps, trial-wise betas, ROI matrices, and latent models.

## ROI Matrix QC and Sensitivity Analysis
ROI-level trial-wise beta vectors are QCed before FA/pPCA with `scripts/06b_qc_roi_matrix.py`. ROI outlier trials are flagged in `metadata_schaefer100_qc.csv`; they are not automatically removed from the main neural analysis.

Low-performing subject/task cells and high missing-RT subject/task cells are also flagged for sensitivity analyses. Missing RT trials are excluded only from RT behavior models, not automatically from neural models. Correct-only and outlier-excluded datasets should be created by explicit command-line flags in downstream scripts.

Final FA/pPCA validation must use fold-aware standardization: scalers are fitted only on training folds and then applied to held-out folds. Global standardization is allowed only for quick exploratory plots or diagnostics, not final cross-validated claims.

Note: `trialwise_roi_betas_schaefer100.csv` may be a z-scored compatibility matrix from prior extraction runs. Future ROI extraction preserves raw ROI means in `trialwise_roi_betas_schaefer100_raw.csv` and z-scored values in `trialwise_roi_betas_schaefer100_zscored.csv`.
