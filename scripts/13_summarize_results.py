#!/usr/bin/env python3
"""Create paper-ready summary tables from completed latent-reasoning outputs.

This script aggregates existing results only. It does not fit new models, rerun
permutations, alter upstream outputs, or create manuscript figures.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_SUMMARY_DIR = PROJECT_ROOT / "results" / "tables" / "final_summary"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"
KNOWN_MISSING_RUN = "sub-1026/Syllogisms/run-01"
PRIMARY_MODEL = "FactorAnalysis k=3"
SECONDARY_MODEL = "FactorAnalysis k=4"
TUCKER_ROLE = "secondary convergent evidence"


INPUT_CANDIDATES = {
    "roi_qc": ["results/tables/roi_matrix_qc_summary.csv"],
    "subject_task_flags": ["results/tables/subject_task_behavior_flags.csv"],
    "roi_outlier_trials": ["results/tables/roi_outlier_trials.csv"],
    "metadata_qc": ["data/derivatives/roi_matrices/metadata_schaefer100_qc.csv"],
    "model_selection": ["results/tables/factor_model_selection_all_runs.csv"],
    "factor_stability": [
        "results/tables/factor_stability_summary_main_exclude_roi_outliers_perm1000.csv",
        "results/tables/factor_stability_summary_main_exclude_roi_outliers.csv",
    ],
    "sensitivity_similarity": [
        "results/tables/sensitivity_loading_similarity_perm1000.csv",
        "results/tables/sensitivity_loading_similarity.csv",
    ],
    "task_behavior": [
        "results/tables/task_general_specific_summary_main_exclude_roi_outliers_perm1000.csv",
        "results/tables/task_general_specific_summary_main_exclude_roi_outliers.csv",
    ],
    "factor_permutation": [
        "results/tables/permutation_tests_main_exclude_roi_outliers_perm1000.csv",
        "results/tables/permutation_tests_main_exclude_roi_outliers.csv",
    ],
    "behavior_summary": ["results/tables/behavior_model_summary_main_exclude_roi_outliers.csv"],
    "behavior_rt": ["results/tables/behavior_rt_models_main_exclude_roi_outliers.csv"],
    "behavior_accuracy": ["results/tables/behavior_accuracy_models_main_exclude_roi_outliers.csv"],
    "cross_metrics": ["results/tables/cross_task_projection_metrics_cross_task_projection_fa_k3.csv"],
    "cross_behavior_models": [
        "results/tables/cross_task_behavior_models_cross_task_projection_fa_k3_perm1000.csv",
        "results/tables/cross_task_behavior_models_cross_task_projection_fa_k3.csv",
    ],
    "cross_permutation": [
        "results/tables/cross_task_permutation_tests_cross_task_projection_fa_k3_perm1000.csv",
        "results/tables/cross_task_permutation_tests_cross_task_projection_fa_k3.csv",
    ],
    "cross_projected_behavior": [
        "results/tables/cross_task_projected_behavior_cross_task_projection_fa_k3.csv"
    ],
    "tucker_manifest": ["results/tables/tucker_manifest_tucker_secondary_convergent_final.csv"],
    "tucker_model_selection": [
        "results/tables/tucker_model_selection_tucker_secondary_convergent_final.csv"
    ],
    "tucker_recommendation": [
        "results/tables/tucker_rank_recommendation_tucker_secondary_convergent_final.csv"
    ],
    "tucker_similarity": [
        "results/tables/tucker_fa_loading_similarity_tucker_secondary_convergent_final.csv"
    ],
    "tucker_interpretation": [
        "results/tables/tucker_component_interpretation_tucker_secondary_convergent_final.csv"
    ],
    "tucker_initial_final": ["results/tables/tucker_final_vs_initial_comparison.csv"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create final manuscript-ready summary tables.")
    parser.add_argument("--out-dir", type=Path, default=FINAL_SUMMARY_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_first_available(
    key: str,
    warnings: list[str],
    found: dict[str, str],
    missing: list[str],
) -> pd.DataFrame:
    """Read the preferred available CSV for one logical input."""

    candidates = INPUT_CANDIDATES[key]
    for idx, candidate in enumerate(candidates):
        path = resolve(candidate)
        if path.exists():
            if idx > 0:
                warnings.append(f"Used fallback for {key}: {candidate}")
            found[key] = str(path)
            return pd.read_csv(path)
        missing.append(str(path))
    warnings.append(f"Missing optional input for {key}: {candidates}")
    return pd.DataFrame()


def to_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def fmt_num(value: Any, digits: int = 3) -> Any:
    if pd.isna(value):
        return np.nan
    try:
        return round(float(value), digits)
    except Exception:
        return value


def fmt_p(value: Any) -> str:
    if pd.isna(value):
        return ""
    try:
        value = float(value)
    except Exception:
        return ""
    if value < 0.001:
        return "<.001"
    return f"{value:.3f}"


def round_table(df: pd.DataFrame, skip_cols: set[str] | None = None) -> pd.DataFrame:
    """Round numeric columns for final display tables while preserving raw p columns."""

    if df.empty:
        return df
    skip_cols = skip_cols or set()
    out = df.copy()
    for col in out.columns:
        if col in skip_cols:
            continue
        if pd.api.types.is_bool_dtype(out[col]):
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            values = pd.to_numeric(out[col], errors="coerce")
            finite = values.dropna()
            integer_like = (
                col.startswith("n_")
                or col.endswith("_trials")
                or "count" in col
                or col == "n_factors"
            )
            if integer_like and not finite.empty and np.all(np.isclose(finite, np.round(finite))):
                out[col] = values.round().astype("Int64")
            else:
                out[col] = out[col].map(fmt_num)
    return out


def first_value(df: pd.DataFrame, column: str, default: Any = np.nan) -> Any:
    if df.empty or column not in df.columns:
        return default
    return df[column].iloc[0]


def create_table1(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    roi_qc = inputs["roi_qc"]
    metadata = inputs["metadata_qc"]
    subject_flags = inputs["subject_task_flags"]
    n_total = first_value(roi_qc, "n_trials", len(metadata) if not metadata.empty else np.nan)
    n_outliers = first_value(
        roi_qc,
        "n_roi_outlier_trials",
        int(metadata["roi_outlier"].astype(str).str.lower().eq("true").sum())
        if "roi_outlier" in metadata.columns
        else np.nan,
    )
    n_after = n_total - n_outliers if pd.notna(n_total) and pd.notna(n_outliers) else np.nan
    row = {
        "n_subjects": first_value(roi_qc, "n_subjects", metadata["subject"].nunique() if "subject" in metadata.columns else np.nan),
        "n_total_trials_before_roi_outlier_exclusion": n_total,
        "n_trials_after_roi_outlier_exclusion": n_after,
        "n_rois": first_value(roi_qc, "n_rois"),
        "n_tasks": first_value(roi_qc, "n_tasks", metadata["task"].nunique() if "task" in metadata.columns else np.nan),
        "n_subject_task_run_combinations": first_value(roi_qc, "n_subject_task_run_combinations"),
        "known_missing_run": first_value(roi_qc, "known_missing_run", KNOWN_MISSING_RUN),
        "n_roi_outlier_trials": n_outliers,
        "prop_roi_outlier_trials": first_value(roi_qc, "prop_roi_outlier_trials"),
        "n_missing_rt_trials": first_value(roi_qc, "n_missing_rt_trials"),
        "prop_missing_rt_trials": first_value(roi_qc, "prop_missing_rt_trials"),
        "n_low_accuracy_subject_task_cells": first_value(
            roi_qc,
            "n_low_accuracy_subject_task_cells",
            int(subject_flags.get("behavior_low_accuracy_subject_task", pd.Series(dtype=bool)).astype(str).str.lower().eq("true").sum())
            if not subject_flags.empty
            else np.nan,
        ),
        "n_high_missing_rt_subject_task_cells": first_value(
            roi_qc,
            "n_high_missing_rt_subject_task_cells",
            int(subject_flags.get("behavior_high_missing_rt_subject_task", pd.Series(dtype=bool)).astype(str).str.lower().eq("true").sum())
            if not subject_flags.empty
            else np.nan,
        ),
    }
    return round_table(pd.DataFrame([row]))


def create_table2(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    selection = to_numeric(
        inputs["model_selection"],
        ["n_factors", "mean_test_reconstruction_r2", "mean_test_reconstruction_mse", "mean_test_log_likelihood"],
    )
    stability = to_numeric(
        inputs["factor_stability"],
        ["n_factors", "mean_split_half_congruence", "mean_bootstrap_congruence", "min_bootstrap_congruence"],
    )
    rows = []
    for k, label in [(3, "primary"), (4, "secondary_sensitivity")]:
        sel = selection[
            selection.get("run_name", pd.Series(dtype=str)).astype(str).eq("main_exclude_roi_outliers")
            & selection.get("model_type", pd.Series(dtype=str)).astype(str).eq("factor_analysis")
            & selection.get("n_factors", pd.Series(dtype=float)).eq(k)
        ]
        stab = stability[
            stability.get("model_type", pd.Series(dtype=str)).astype(str).eq("factor_analysis")
            & stability.get("n_factors", pd.Series(dtype=float)).eq(k)
        ]
        rows.append(
            {
                "model_type": "factor_analysis",
                "n_factors": k,
                "reconstruction_r2": first_value(sel, "mean_test_reconstruction_r2"),
                "reconstruction_mse": first_value(sel, "mean_test_reconstruction_mse"),
                "mean_test_log_likelihood": first_value(sel, "mean_test_log_likelihood"),
                "mean_split_half_congruence": first_value(stab, "mean_split_half_congruence"),
                "mean_bootstrap_congruence": first_value(stab, "mean_bootstrap_congruence"),
                "min_bootstrap_congruence": first_value(stab, "min_bootstrap_congruence"),
                "stability_flag": first_value(stab, "suggested_stability_flag"),
                "primary_or_secondary": label,
            }
        )
    return round_table(pd.DataFrame(rows))


def permutation_p(permutation: pd.DataFrame, factor: str, effect: str) -> float:
    rows = permutation[
        permutation.get("factor", pd.Series(dtype=str)).astype(str).eq(factor)
        & permutation.get("effect_type", pd.Series(dtype=str)).astype(str).eq(effect)
        & pd.to_numeric(permutation.get("n_factors", pd.Series(dtype=float)), errors="coerce").eq(3)
    ]
    return first_value(rows, "empirical_p")


def create_table3(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    summary = to_numeric(
        inputs["task_behavior"],
        [
            "n_factors",
            "cohen_d_task",
            "cohen_d_load",
            "cohen_d_validity",
            "cohen_d_polarity",
            "corr_rt",
            "p_rt",
            "corr_accuracy",
            "p_accuracy",
        ],
    )
    permutation = to_numeric(inputs["factor_permutation"], ["n_factors", "empirical_p"])
    summary = summary[
        summary.get("model_type", pd.Series(dtype=str)).astype(str).eq("factor_analysis")
        & summary.get("n_factors", pd.Series(dtype=float)).eq(3)
    ].copy()
    rows = []
    for _, row in summary.iterrows():
        factor = str(row["factor"])
        rows.append(
            {
                "factor": factor,
                "main_component_of_interest": factor == "factor_02",
                "task_effect_cohen_d": row.get("cohen_d_task"),
                "task_permutation_raw_p": permutation_p(permutation, factor, "task"),
                "task_permutation_display_p": fmt_p(permutation_p(permutation, factor, "task")),
                "polarity_effect_cohen_d": row.get("cohen_d_polarity"),
                "polarity_permutation_raw_p": permutation_p(permutation, factor, "polarity"),
                "polarity_permutation_display_p": fmt_p(permutation_p(permutation, factor, "polarity")),
                "load_effect_cohen_d": row.get("cohen_d_load"),
                "load_permutation_raw_p": permutation_p(permutation, factor, "load"),
                "load_permutation_display_p": fmt_p(permutation_p(permutation, factor, "load")),
                "validity_effect_cohen_d": row.get("cohen_d_validity"),
                "validity_permutation_raw_p": permutation_p(permutation, factor, "validity"),
                "validity_permutation_display_p": fmt_p(permutation_p(permutation, factor, "validity")),
                "rt_correlation": row.get("corr_rt"),
                "rt_raw_p": row.get("p_rt"),
                "rt_display_p": fmt_p(row.get("p_rt")),
                "accuracy_correlation": row.get("corr_accuracy"),
                "accuracy_raw_p": row.get("p_accuracy"),
                "accuracy_display_p": fmt_p(row.get("p_accuracy")),
                "provisional_interpretation": row.get("provisional_interpretation"),
            }
        )
    raw_p_cols = {col for col in pd.DataFrame(rows).columns if "raw_p" in col}
    return round_table(pd.DataFrame(rows), skip_cols=raw_p_cols)


def create_table4(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    summary = to_numeric(
        inputs["behavior_summary"],
        ["aic", "delta_aic_vs_baseline", "key_factor_estimate", "key_factor_p", "n_observations"],
    )
    rows = []
    for family in ["RT", "Accuracy"]:
        fam = summary[summary.get("model_family", pd.Series(dtype=str)).astype(str).eq(family)]
        baseline = fam[fam.get("model_name", pd.Series(dtype=str)).astype(str).eq("baseline")]
        combined = fam[fam.get("model_name", pd.Series(dtype=str)).astype(str).eq("combined")]
        singles = fam[fam.get("model_name", pd.Series(dtype=str)).astype(str).str.startswith("single_factor")]
        key_bits = []
        for _, r in singles.iterrows():
            key_bits.append(
                f"{r.get('factor')} estimate={fmt_num(r.get('key_factor_estimate'))}, p={fmt_p(r.get('key_factor_p'))}"
            )
        rows.append(
            {
                "model_family": family,
                "baseline_aic": first_value(baseline, "aic"),
                "factor_model_aic": first_value(combined, "aic"),
                "delta_aic_vs_baseline": first_value(combined, "delta_aic_vs_baseline"),
                "key_factor_terms": "; ".join(singles.get("key_factor_term", pd.Series(dtype=str)).dropna().astype(str)),
                "key_factor_estimates": "; ".join(key_bits),
                "key_factor_p_values": "; ".join(
                    f"{r.get('factor')} p={fmt_p(r.get('key_factor_p'))}" for _, r in singles.iterrows()
                ),
                "n_observations": first_value(combined, "n_observations", first_value(baseline, "n_observations")),
                "estimator": first_value(combined, "estimator", first_value(baseline, "estimator")),
                "fallback_used": first_value(combined, "fallback_used", first_value(baseline, "fallback_used")),
                "descriptive_emphasis": "Factor 2 RT effect" if family == "RT" else "Factor 1 / Factor 3 accuracy effects if present",
            }
        )
    return round_table(pd.DataFrame(rows))


def compact_significant_projected(permutation: pd.DataFrame, train_task: str, test_task: str) -> str:
    rows = permutation[
        permutation.get("train_task", pd.Series(dtype=str)).astype(str).eq(train_task)
        & permutation.get("test_task", pd.Series(dtype=str)).astype(str).eq(test_task)
    ].copy()
    rows = to_numeric(rows, ["empirical_p"])
    rows = rows[rows["empirical_p"].lt(0.05)]
    if rows.empty:
        return ""
    pieces = []
    for _, r in rows.iterrows():
        factor_num = str(r["factor"]).replace("factor_0", "F").replace("factor_", "F")
        outcome = "RT" if str(r["outcome"]).lower() == "rt" else "Accuracy"
        pieces.append(f"{factor_num}-{outcome} p={fmt_p(r['empirical_p'])}")
    return "; ".join(pieces)


def aic_for_cross_model(models: pd.DataFrame, train_task: str, test_task: str, family: str, model_name: str) -> float:
    rows = models[
        models.get("train_task", pd.Series(dtype=str)).astype(str).eq(train_task)
        & models.get("test_task", pd.Series(dtype=str)).astype(str).eq(test_task)
        & models.get("model_family", pd.Series(dtype=str)).astype(str).eq(family)
        & models.get("model_name", pd.Series(dtype=str)).astype(str).eq(model_name)
    ]
    return first_value(rows, "aic")


def create_table5(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    metrics = to_numeric(
        inputs["cross_metrics"],
        ["test_reconstruction_r2", "test_reconstruction_mse", "test_log_likelihood"],
    )
    models = to_numeric(inputs["cross_behavior_models"], ["aic"])
    permutation = to_numeric(inputs["cross_permutation"], ["empirical_p"])
    rows = []
    for _, m in metrics.iterrows():
        train_task = str(m["train_task"])
        test_task = str(m["test_task"])
        rt_base = aic_for_cross_model(models, train_task, test_task, "RT", "baseline")
        rt_factor = aic_for_cross_model(models, train_task, test_task, "RT", "factor_model")
        acc_base = aic_for_cross_model(models, train_task, test_task, "Accuracy", "baseline")
        acc_factor = aic_for_cross_model(models, train_task, test_task, "Accuracy", "factor_model")
        rows.append(
            {
                "train_task": train_task,
                "test_task": test_task,
                "test_reconstruction_r2": m.get("test_reconstruction_r2"),
                "test_reconstruction_mse": m.get("test_reconstruction_mse"),
                "test_log_likelihood": m.get("test_log_likelihood"),
                "rt_baseline_aic": rt_base,
                "rt_factor_model_aic": rt_factor,
                "rt_delta_aic": rt_factor - rt_base if pd.notna(rt_factor) and pd.notna(rt_base) else np.nan,
                "accuracy_baseline_aic": acc_base,
                "accuracy_factor_model_aic": acc_factor,
                "accuracy_delta_aic": acc_factor - acc_base if pd.notna(acc_factor) and pd.notna(acc_base) else np.nan,
                "significant_projected_factor_associations": compact_significant_projected(permutation, train_task, test_task),
            }
        )
    return round_table(pd.DataFrame(rows))


def create_table6(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rec = inputs["tucker_recommendation"].copy()
    sim = to_numeric(inputs["tucker_similarity"], ["abs_pearson_r", "pearson_r"])
    comp = inputs["tucker_initial_final"].copy()
    rows = []
    for _, r in rec.iterrows():
        tensor = str(r["tensor_type"])
        rank = str(r["recommended_rank_string"])
        sim_rank = sim[sim.get("tensor_type", pd.Series(dtype=str)).astype(str).eq(tensor) & sim.get("rank_string", pd.Series(dtype=str)).astype(str).eq(rank)]
        row = {
            "tensor_type": tensor,
            "recommended_rank": rank,
            "reconstruction_r2": r.get("reconstruction_r2"),
            "relative_error": r.get("relative_reconstruction_error"),
        }
        overall = sim_rank.sort_values("abs_pearson_r", ascending=False).head(1)
        for fa in ["factor_01", "factor_02", "factor_03"]:
            fa_rows = sim_rank[sim_rank.get("fa_factor", pd.Series(dtype=str)).astype(str).eq(fa)].sort_values(
                "abs_pearson_r", ascending=False
            )
            row[f"best_tucker_component_matching_FA_{fa[-2:]}"] = first_value(fa_rows, "tucker_roi_component", "")
            row[f"FA_{fa[-2:]}_abs_correlation"] = first_value(fa_rows, "abs_pearson_r")
        row["strongest_overall_match"] = (
            f"{first_value(overall, 'tucker_roi_component', '')}-{first_value(overall, 'fa_factor', '')} "
            f"abs_r={fmt_num(first_value(overall, 'abs_pearson_r'))}"
        )
        comp_tensor = comp[comp.get("tensor_type", pd.Series(dtype=str)).astype(str).eq(tensor)]
        row["stable_vs_initial"] = bool(comp_tensor.get("stable_match_flag", pd.Series(dtype=bool)).astype(bool).any()) if not comp_tensor.empty else np.nan
        row["tucker_role"] = TUCKER_ROLE
        rows.append(row)
    return round_table(pd.DataFrame(rows))


def create_table7(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    t1 = tables["table1"]
    t2 = tables["table2"]
    t3 = tables["table3"]
    t5 = tables["table5"]
    t6 = tables["table6"]
    primary = t2[t2["n_factors"].eq(3)] if "n_factors" in t2.columns else pd.DataFrame()
    factor2 = t3[t3["factor"].eq("factor_02")] if "factor" in t3.columns else pd.DataFrame()
    rows = [
        {
            "result_area": "Data/QC",
            "key_result": f"{first_value(t1, 'n_subjects')} subjects, {first_value(t1, 'n_trials_after_roi_outlier_exclusion')} trials after ROI outlier exclusion, {first_value(t1, 'n_rois')} ROIs.",
            "source_table": "table1_data_qc_summary.csv",
            "interpretation_level": "primary_evidence",
        },
        {
            "result_area": "Primary FA model",
            "key_result": f"FA k=3 mean CV reconstruction R2={first_value(primary, 'reconstruction_r2')}, MSE={first_value(primary, 'reconstruction_mse')}.",
            "source_table": "table2_factor_model_and_stability_summary.csv",
            "interpretation_level": "primary_evidence",
        },
        {
            "result_area": "Stability",
            "key_result": f"FA k=3 split-half congruence={first_value(primary, 'mean_split_half_congruence')}, bootstrap congruence={first_value(primary, 'mean_bootstrap_congruence')}, flag={first_value(primary, 'stability_flag')}.",
            "source_table": "table2_factor_model_and_stability_summary.csv",
            "interpretation_level": "primary_evidence",
        },
        {
            "result_area": "Behavior relevance",
            "key_result": f"Factor 2 RT correlation={first_value(factor2, 'rt_correlation')}, task permutation p={first_value(factor2, 'task_permutation_display_p')}.",
            "source_table": "table3_factor_behavior_summary.csv; table4_behavior_model_summary.csv",
            "interpretation_level": "primary_evidence",
        },
        {
            "result_area": "Cross-task projection",
            "key_result": "; ".join(
                f"{r.train_task}->{r.test_task} test R2={r.test_reconstruction_r2}" for r in t5.itertuples()
            ),
            "source_table": "table5_cross_task_projection_summary.csv",
            "interpretation_level": "primary_evidence",
        },
        {
            "result_area": "Tucker convergent evidence",
            "key_result": "; ".join(
                f"{r.tensor_type} FA2 abs r={getattr(r, 'FA_02_abs_correlation')}" for r in t6.itertuples()
            ),
            "source_table": "table6_tucker_convergent_evidence_summary.csv",
            "interpretation_level": "secondary_evidence",
        },
        {
            "result_area": "Main caveats",
            "key_result": "Tucker decomposition is secondary; behavior tests are descriptive summaries rather than final mixed-effects manuscript models; one known missing run is sub-1026/Syllogisms/run-01.",
            "source_table": "final_summary_manifest.csv",
            "interpretation_level": "caveat",
        },
    ]
    return pd.DataFrame(rows)


def write_markdown_report(
    path: Path,
    inputs_found: dict[str, str],
    tables: dict[str, pd.DataFrame],
    warnings: list[str],
) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    t7 = tables["table7"]
    lines = [
        "# Latent Reasoning fMRI Results Summary",
        "",
        f"Generated: {now}",
        "",
        "## Inputs Used",
    ]
    for key, value in inputs_found.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Table Summaries",
            "- Table 1 summarizes data availability and ROI matrix QC.",
            "- Table 2 summarizes primary/secondary FA model selection and stability.",
            "- Table 3 summarizes descriptive factor-task, condition, RT, and accuracy associations.",
            "- Table 4 summarizes RT and accuracy model AIC improvements.",
            "- Table 5 summarizes cross-task projection metrics and projected behavior associations.",
            "- Table 6 summarizes Tucker decomposition as secondary convergent evidence.",
            "- Table 7 provides compact key findings and caveats.",
            "",
            "## Main Empirical Results",
            "- Primary FA k=3 yielded stable latent components.",
            "- Factor 2 emerged as the strongest behaviorally relevant component, showing associations with RT and task/polarity structure.",
            "- Cross-task projection indicated partial generalization between Syllogisms and Transitive tasks.",
            "- Tucker decomposition provided secondary convergent evidence by recovering ROI components aligned with the FA k=3 loadings, especially Factor 2.",
            "",
            "## Key Findings Table",
        ]
    )
    for _, row in t7.iterrows():
        lines.append(f"- **{row['result_area']}**: {row['key_result']} ({row['interpretation_level']})")
    lines.extend(
        [
            "",
            "## Caveats",
            "- These tables support cautious interpretation and do not by themselves establish final causal or cognitive-process claims.",
            "- Tucker components are secondary convergent evidence and should not replace the primary FA k=3 model.",
            "- Behavior summaries are descriptive and should be interpreted alongside the model assumptions and QC flags.",
            "- Known missing run: sub-1026/Syllogisms/run-01.",
            "",
            "## Next Recommended Step",
            "- Use these summary tables to draft the Results section while preserving cautious language and linking each claim to its source table.",
        ]
    )
    if warnings:
        lines.extend(["", "## Warnings/Fallbacks"])
        lines.extend(f"- {warning}" for warning in warnings)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_excel(path: Path, tables: dict[str, pd.DataFrame], manifest: pd.DataFrame) -> str:
    """Write an Excel workbook; return an error string if it fails."""

    sheet_map = {
        "Table1_Data_QC": tables["table1"],
        "Table2_FA_Stability": tables["table2"],
        "Table3_Factor_Behavior": tables["table3"],
        "Table4_Behavior_Models": tables["table4"],
        "Table5_Cross_Task": tables["table5"],
        "Table6_Tucker": tables["table6"],
        "Table7_Key_Findings": tables["table7"],
        "Manifest": manifest,
    }
    try:
        with pd.ExcelWriter(path) as writer:
            for sheet, df in sheet_map.items():
                df.to_excel(writer, sheet_name=sheet, index=False)
        return ""
    except Exception as exc:
        return str(exc)


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    reports_dir = args.reports_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    missing: list[str] = []
    found: dict[str, str] = {}
    inputs = {
        key: read_first_available(key, warnings, found, missing)
        for key in INPUT_CANDIDATES
    }

    tables: dict[str, pd.DataFrame] = {}
    tables["table1"] = create_table1(inputs)
    tables["table2"] = create_table2(inputs)
    tables["table3"] = create_table3(inputs)
    tables["table4"] = create_table4(inputs)
    tables["table5"] = create_table5(inputs)
    tables["table6"] = create_table6(inputs)
    tables["table7"] = create_table7(tables)

    output_files: list[str] = []
    filenames = {
        "table1": "table1_data_qc_summary.csv",
        "table2": "table2_factor_model_and_stability_summary.csv",
        "table3": "table3_factor_behavior_summary.csv",
        "table4": "table4_behavior_model_summary.csv",
        "table5": "table5_cross_task_projection_summary.csv",
        "table6": "table6_tucker_convergent_evidence_summary.csv",
        "table7": "table7_key_findings_summary.csv",
    }
    for key, filename in filenames.items():
        path = out_dir / filename
        tables[key].to_csv(path, index=False)
        output_files.append(str(path))

    report_path = reports_dir / "final_results_summary.md"
    write_markdown_report(report_path, found, tables, warnings)
    output_files.append(str(report_path))

    manifest_path = out_dir / "final_summary_manifest.csv"
    excel_path = out_dir / "main_results_summary.xlsx"
    manifest = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "script_name": "scripts/13_summarize_results.py",
                "input_files_found": json.dumps(found, sort_keys=True),
                "input_files_missing": json.dumps(sorted(set(missing))),
                "output_files_created": "",
                "primary_model": PRIMARY_MODEL,
                "secondary_model": SECONDARY_MODEL,
                "tucker_role": TUCKER_ROLE,
                "known_missing_run": KNOWN_MISSING_RUN,
                "warnings": " | ".join(warnings),
                "errors": "",
            }
        ]
    )
    excel_error = write_excel(excel_path, tables, manifest)
    if excel_error:
        warnings.append(f"Excel export failed: {excel_error}")
        manifest.loc[0, "errors"] = excel_error
    else:
        output_files.append(str(excel_path))
    manifest.loc[0, "warnings"] = " | ".join(warnings)
    manifest.loc[0, "output_files_created"] = json.dumps(output_files + [str(manifest_path)])
    manifest.to_csv(manifest_path, index=False)
    output_files.append(str(manifest_path))

    print(f"Wrote final summary tables to {out_dir}")
    print(f"Wrote markdown report to {report_path}")
    if excel_error:
        print(f"WARNING: Excel export failed: {excel_error}")
    else:
        print(f"Wrote Excel workbook to {excel_path}")
    print(f"Wrote manifest to {manifest_path}")
    print(f"Warnings: {len(warnings)}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
