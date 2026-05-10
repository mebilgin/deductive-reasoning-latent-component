# Behavioral Model Coefficients: RT and Accuracy

Generated from:
- `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavior_rt_models_main_exclude_roi_outliers.csv`
- `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavior_accuracy_models_main_exclude_roi_outliers.csv`
- `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavior_model_summary_main_exclude_roi_outliers.csv`
- `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavior_model_manifest_main_exclude_roi_outliers.csv`

Outputs:
- Focused coefficient table, excluding nuisance subject fixed-effect dummy terms: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavioral_model_coefficients_focused.csv`
- Full coefficient table, including subject fixed-effect dummy terms: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavioral_model_coefficients_full_with_subject_fe.csv`
- Model-level AIC summary: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavioral_model_aic_summary.csv`
- Excel workbook with focused/full/summary/manifest sheets: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavioral_model_coefficients_rt_accuracy.xlsx`

Interpretation notes:
- RT outcome is modeled on the log-RT scale.
- Accuracy outcome is modeled as binomial/log-odds.
- RT models used `OLS_subject_fixed_effects_clusterSE` because MixedLM returned non-finite log-likelihood; this is recorded in `fallback_used` and `notes`.
- Accuracy models used `GLM_binomial_subject_fixed_effects_clusterSE`.
- `std_error` is subject-clustered SE for these behavior-model outputs.
- Coefficient-level empirical permutation p-values were not computed in the current behavior-model outputs; `p_value` is the fitted model coefficient p-value, and `empirical_p` is left blank with a note.
- `aic`, `bic`, and `delta_aic_vs_baseline` are repeated on each coefficient row for convenience; use `behavioral_model_aic_summary.csv` for one row per model.
