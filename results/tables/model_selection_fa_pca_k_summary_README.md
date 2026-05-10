# FA/PCA Model Selection k Summary

Main table: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\model_selection_fa_pca_k_summary_main.csv`
All-runs table: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\model_selection_fa_pca_k_summary_all_runs.csv`

Columns:
- `cv_r2_mean`, `cv_r2_sd`: leave-run-out CV reconstruction R2.
- `cv_mse_mean`, `cv_mse_sd`: leave-run-out CV reconstruction MSE.
- `split_half_*`, `bootstrap_*`: stability metrics from validation outputs; available only for main FA k=3 and k=4 in the current run outputs.
- `cv_convergence_status`: derived from `n_failed_folds`; all current rows have zero failed CV folds.
- `convergence_info`: notes that sklearn convergence warnings were not stored as a separate output column.

Model fitting max_iter: `1000`; tol: `0.01`.
Package versions from manifest: `{"numpy": "2.4.4", "pandas": "3.0.2", "python": "3.14.4", "sklearn": "1.8.0"}`.