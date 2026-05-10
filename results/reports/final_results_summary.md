# Latent Reasoning fMRI Results Summary

Generated: 2026-05-06T10:40:17

## Inputs Used
- roi_qc: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\roi_matrix_qc_summary.csv`
- subject_task_flags: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\subject_task_behavior_flags.csv`
- roi_outlier_trials: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\roi_outlier_trials.csv`
- metadata_qc: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\data\derivatives\roi_matrices\metadata_schaefer100_qc.csv`
- model_selection: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\factor_model_selection_all_runs.csv`
- factor_stability: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\factor_stability_summary_main_exclude_roi_outliers_perm1000.csv`
- sensitivity_similarity: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\sensitivity_loading_similarity_perm1000.csv`
- task_behavior: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\task_general_specific_summary_main_exclude_roi_outliers_perm1000.csv`
- factor_permutation: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\permutation_tests_main_exclude_roi_outliers_perm1000.csv`
- behavior_summary: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavior_model_summary_main_exclude_roi_outliers.csv`
- behavior_rt: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavior_rt_models_main_exclude_roi_outliers.csv`
- behavior_accuracy: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\behavior_accuracy_models_main_exclude_roi_outliers.csv`
- cross_metrics: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\cross_task_projection_metrics_cross_task_projection_fa_k3.csv`
- cross_behavior_models: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\cross_task_behavior_models_cross_task_projection_fa_k3_perm1000.csv`
- cross_permutation: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\cross_task_permutation_tests_cross_task_projection_fa_k3_perm1000.csv`
- cross_projected_behavior: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\cross_task_projected_behavior_cross_task_projection_fa_k3.csv`
- tucker_manifest: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\tucker_manifest_tucker_secondary_convergent_final.csv`
- tucker_model_selection: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\tucker_model_selection_tucker_secondary_convergent_final.csv`
- tucker_recommendation: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\tucker_rank_recommendation_tucker_secondary_convergent_final.csv`
- tucker_similarity: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\tucker_fa_loading_similarity_tucker_secondary_convergent_final.csv`
- tucker_interpretation: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\tucker_component_interpretation_tucker_secondary_convergent_final.csv`
- tucker_initial_final: `C:\Users\memre\OneDrive\Desktop\latent-reasoning\reasoning_latent_factors\results\tables\tucker_final_vs_initial_comparison.csv`

## Table Summaries
- Table 1 summarizes data availability and ROI matrix QC.
- Table 2 summarizes primary/secondary FA model selection and stability.
- Table 3 summarizes descriptive factor-task, condition, RT, and accuracy associations.
- Table 4 summarizes RT and accuracy model AIC improvements.
- Table 5 summarizes cross-task projection metrics and projected behavior associations.
- Table 6 summarizes Tucker decomposition as secondary convergent evidence.
- Table 7 provides compact key findings and caveats.

## Main Empirical Results
- Primary FA k=3 yielded stable latent components.
- Factor 2 emerged as the strongest behaviorally relevant component, showing associations with RT and task/polarity structure.
- Cross-task projection indicated partial generalization between Syllogisms and Transitive tasks.
- Tucker decomposition provided secondary convergent evidence by recovering ROI components aligned with the FA k=3 loadings, especially Factor 2.

## Key Findings Table
- **Data/QC**: 17 subjects, 1187 trials after ROI outlier exclusion, 100 ROIs. (primary_evidence)
- **Primary FA model**: FA k=3 mean CV reconstruction R2=0.581, MSE=0.413. (primary_evidence)
- **Stability**: FA k=3 split-half congruence=0.95, bootstrap congruence=0.978, flag=stable. (primary_evidence)
- **Behavior relevance**: Factor 2 RT correlation=0.183, task permutation p=<.001. (primary_evidence)
- **Cross-task projection**: Syllogisms->Transitive test R2=0.597; Transitive->Syllogisms test R2=0.569 (primary_evidence)
- **Tucker convergent evidence**: load FA2 abs r=0.789; validity FA2 abs r=0.762; polarity FA2 abs r=0.853 (secondary_evidence)
- **Main caveats**: Tucker decomposition is secondary; behavior tests are descriptive summaries rather than final mixed-effects manuscript models; one known missing run is sub-1026/Syllogisms/run-01. (caveat)

## Caveats
- These tables support cautious interpretation and do not by themselves establish final causal or cognitive-process claims.
- Tucker components are secondary convergent evidence and should not replace the primary FA k=3 model.
- Behavior summaries are descriptive and should be interpreted alongside the model assumptions and QC flags.
- Known missing run: sub-1026/Syllogisms/run-01.

## Next Recommended Step
- Use these summary tables to draft the Results section while preserving cautious language and linking each claim to its source table.
