#!/usr/bin/env python3
"""Cross-task projection analysis for FA/pPCA latent factor spaces.

For each task direction, this script learns a latent ROI factor space from one
reasoning task and projects the other task into that held-out space. It writes
reconstruction metrics, projected behavior summaries, simple behavior models,
permutation controls, loadings, fitted models, and diagnostic plots.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.preprocessing import StandardScaler

from utils_standardization import get_roi_columns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROI_MATRIX = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "roi_matrices"
    / "trialwise_roi_betas_schaefer100.csv"
)
DEFAULT_METADATA = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "roi_matrices"
    / "metadata_schaefer100_qc.csv"
)
DEFAULT_ROI_LABELS = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "roi_matrices"
    / "roi_labels_schaefer100.csv"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIG_DIR = PROJECT_ROOT / "results" / "figures"
DEFAULT_MODEL_OUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "latent_models"
    / "cross_task_projection"
)
DEFAULT_RUN_NAME = "cross_task_projection_fa_k3"
KNOWN_MISSING_RUN = "sub-1026/Syllogisms/run-01"


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description="Train task-specific FA/PCA spaces and project the held-out task."
    )
    parser.add_argument("--roi-matrix", type=Path, default=DEFAULT_ROI_MATRIX)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--roi-labels", type=Path, default=DEFAULT_ROI_LABELS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--model-out-dir", type=Path, default=DEFAULT_MODEL_OUT_DIR)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Optional suffix appended to output filenames while preserving run_name inside tables.",
    )
    parser.add_argument("--n-factors", type=int, default=3)
    parser.add_argument("--model-type", choices=["factor_analysis", "pca"], default="factor_analysis")
    parser.add_argument(
        "--exclude-roi-outliers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude roi_outlier trials. Default: true.",
    )
    parser.add_argument("--standardization", choices=["fold_zscore", "none"], default="fold_zscore")
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=0.01)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def output_run_name(run_name: str, suffix: str) -> str:
    """Return the run-name segment used in output filenames."""

    return f"{run_name}{suffix}" if suffix else run_name


def output_paths(
    out_dir: Path,
    fig_dir: Path,
    model_out_dir: Path,
    run_name: str,
    suffix: str = "",
) -> dict[str, Path]:
    """Return all output paths."""

    file_run_name = output_run_name(run_name, suffix)
    return {
        "metrics": out_dir / f"cross_task_projection_metrics_{file_run_name}.csv",
        "projected_behavior": out_dir / f"cross_task_projected_behavior_{file_run_name}.csv",
        "behavior_models": out_dir / f"cross_task_behavior_models_{file_run_name}.csv",
        "permutation": out_dir / f"cross_task_permutation_tests_{file_run_name}.csv",
        "manifest": out_dir / f"cross_task_projection_manifest_{file_run_name}.csv",
        "projected_scores": model_out_dir / f"projected_factor_scores_{file_run_name}.csv",
        "loadings": model_out_dir / f"cross_task_loadings_{file_run_name}.csv",
        "reconstruction_fig": fig_dir / f"cross_task_reconstruction_{file_run_name}.png",
        "rt_corr_fig": fig_dir / f"cross_task_rt_correlations_{file_run_name}.png",
        "condition_fig": fig_dir / f"cross_task_factor_scores_by_condition_{file_run_name}.png",
        "model_dir": model_out_dir / "models",
    }


def ensure_outputs(paths: dict[str, Path], run_name: str, overwrite: bool) -> None:
    """Protect existing outputs unless --overwrite is passed."""

    for key, path in paths.items():
        if key == "model_dir":
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
    existing = [path for key, path in paths.items() if key != "model_dir" and path.exists()]
    existing.extend(paths["model_dir"].glob(f"{run_name}_train-*.pkl"))
    if existing and not overwrite:
        raise SystemExit(
            "ERROR: cross-task projection outputs already exist. Pass --overwrite to replace them.\n"
            + "\n".join(str(path) for path in existing)
        )
    if overwrite:
        for path in existing:
            if path.is_file():
                path.unlink()


def parse_bool_series(series: pd.Series) -> pd.Series:
    """Parse booleans saved with mixed CSV representations."""

    if series.dtype == bool:
        return series.fillna(False)
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "t"})


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Load ROI matrix, metadata, labels, and ROI columns."""

    roi_matrix_path = resolve_path(args.roi_matrix)
    metadata_path = resolve_path(args.metadata)
    roi_labels_path = resolve_path(args.roi_labels)
    for label, path in [
        ("ROI matrix", roi_matrix_path),
        ("metadata", metadata_path),
        ("ROI labels", roi_labels_path),
    ]:
        if not path.is_file():
            raise SystemExit(f"ERROR: {label} not found: {path}")

    roi_df = pd.read_csv(roi_matrix_path)
    metadata = pd.read_csv(metadata_path)
    roi_labels = pd.read_csv(roi_labels_path)
    roi_cols = get_roi_columns(roi_df)
    if len(roi_df) != len(metadata):
        raise SystemExit(
            f"ERROR: ROI rows ({len(roi_df)}) do not match metadata rows ({len(metadata)})."
        )
    if len(roi_cols) != 100:
        logging.warning("Expected 100 ROI columns, found %s.", len(roi_cols))
    return roi_df, metadata, roi_labels, roi_cols


def prepare_dataset(
    roi_df: pd.DataFrame,
    metadata: pd.DataFrame,
    roi_cols: list[str],
    exclude_roi_outliers: bool,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, int]]:
    """Apply neural-analysis filters and return numeric ROI matrix plus metadata."""

    meta = metadata.reset_index(drop=True).copy()
    for column in [
        "roi_outlier",
        "has_missing_rt",
        "usable_behavior_rt",
        "behavior_low_accuracy_subject_task",
        "behavior_high_missing_rt_subject_task",
    ]:
        if column in meta.columns:
            meta[column] = parse_bool_series(meta[column])

    include = pd.Series(True, index=meta.index)
    if exclude_roi_outliers and "roi_outlier" in meta.columns:
        include &= ~meta["roi_outlier"]

    meta = meta.loc[include].reset_index(drop=True)
    X = roi_df.loc[include, roi_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    meta["subject"] = meta["subject"].astype(str)
    meta["task"] = meta["task"].astype(str)
    counts = {
        "rows_before_filtering": int(len(metadata)),
        "rows_after_filtering": int(len(meta)),
        "n_roi_outlier_excluded": int(len(metadata) - len(meta)) if exclude_roi_outliers else 0,
    }
    return X, meta, counts


def canonical_task(task: str) -> str:
    text = str(task).lower()
    if "syllog" in text:
        return "Syllogisms"
    if "trans" in text:
        return "Transitive"
    return str(task)


def make_model(model_type: str, n_factors: int, random_state: int, max_iter: int, tol: float) -> Any:
    """Instantiate sklearn latent model."""

    if model_type == "factor_analysis":
        return FactorAnalysis(
            n_components=n_factors,
            random_state=random_state,
            max_iter=max_iter,
            tol=tol,
            svd_method="randomized",
        )
    if model_type == "pca":
        return PCA(n_components=n_factors, svd_solver="full", random_state=random_state)
    raise ValueError(f"Unsupported model_type: {model_type}")


def reconstruct(model: Any, model_type: str, X: np.ndarray) -> np.ndarray:
    """Reconstruct X from fitted latent scores."""

    if model_type == "factor_analysis":
        return model.transform(X) @ model.components_ + model.mean_
    if model_type == "pca":
        return model.inverse_transform(model.transform(X))
    raise ValueError(f"Unsupported model_type: {model_type}")


def reconstruction_metrics(
    model: Any,
    model_type: str,
    X: np.ndarray,
    baseline_mean: np.ndarray,
) -> tuple[float, float]:
    """Compute reconstruction MSE and R2 with a train-fold baseline mean."""

    X_hat = reconstruct(model, model_type, X)
    residual = X - X_hat
    mse = float(np.mean(residual**2))
    sse = float(np.sum(residual**2))
    sst = float(np.sum((X - baseline_mean) ** 2))
    r2 = np.nan if sst <= 1e-12 else float(1.0 - sse / sst)
    return mse, r2


def standardize_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
    standardization: str,
) -> tuple[np.ndarray, np.ndarray, Any | None]:
    """Fit preprocessing on train only and apply to both train and test."""

    if standardization == "none":
        return X_train, X_test, None
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return (
        np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0),
        scaler,
    )


def factor_columns(n_factors: int) -> list[str]:
    return [f"factor_{idx:02d}" for idx in range(1, n_factors + 1)]


def metadata_output_columns(meta: pd.DataFrame) -> list[str]:
    """Select trial metadata columns for projected score output."""

    preferred = [
        "subject",
        "task",
        "run",
        "trial_index",
        "beta_volume_index",
        "trial_type_corrected",
        "load",
        "validity",
        "polarity",
        "accuracy",
        "response_time",
        "usable_behavior_rt",
        "roi_outlier",
    ]
    return [column for column in preferred if column in meta.columns]


def make_projected_score_frame(
    meta: pd.DataFrame,
    scores: np.ndarray,
    train_task: str,
    test_task: str,
    is_train: bool,
    n_factors: int,
) -> pd.DataFrame:
    """Create one projected factor-score table chunk."""

    frame = meta.loc[:, metadata_output_columns(meta)].copy().reset_index(drop=True)
    frame.insert(0, "train_task", train_task)
    frame.insert(1, "test_task", test_task)
    frame.insert(2, "is_train", bool(is_train))
    frame.insert(3, "is_test", not bool(is_train))
    for idx, column in enumerate(factor_columns(n_factors)):
        frame[column] = scores[:, idx]
    return frame


def label_table(roi_labels: pd.DataFrame, roi_cols: list[str]) -> pd.DataFrame:
    """Return ROI labels aligned to ROI columns."""

    labels = roi_labels.copy()
    if "column" not in labels.columns:
        labels["column"] = roi_cols[: len(labels)]
    if "roi_label" not in labels.columns:
        labels["roi_label"] = labels["column"]
    labels = labels.set_index("column", drop=False).reindex(roi_cols).reset_index(drop=True)
    labels["column"] = roi_cols
    labels["roi_label"] = labels["roi_label"].fillna(labels["column"])
    return labels


def make_loading_frame(
    model: Any,
    roi_labels: pd.DataFrame,
    roi_cols: list[str],
    train_task: str,
    model_type: str,
    n_factors: int,
) -> pd.DataFrame:
    """Create ROI x factor loading rows."""

    labels = label_table(roi_labels, roi_cols)
    frame = pd.DataFrame(
        {
            "train_task": train_task,
            "model_type": model_type,
            "n_factors": n_factors,
            "roi": roi_cols,
            "roi_label": labels["roi_label"].to_numpy(),
        }
    )
    loadings = model.components_.T
    for idx, column in enumerate(factor_columns(n_factors)):
        frame[column] = loadings[:, idx]
    return frame


def cohen_d(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> float:
    """Cohen's d using pooled SD."""

    a_arr = pd.to_numeric(pd.Series(a), errors="coerce").dropna().to_numpy(dtype=float)
    b_arr = pd.to_numeric(pd.Series(b), errors="coerce").dropna().to_numpy(dtype=float)
    if len(a_arr) < 2 or len(b_arr) < 2:
        return np.nan
    pooled = np.sqrt(((len(a_arr) - 1) * np.var(a_arr, ddof=1) + (len(b_arr) - 1) * np.var(b_arr, ddof=1)) / (len(a_arr) + len(b_arr) - 2))
    if pooled <= 1e-12:
        return np.nan
    return float((np.mean(a_arr) - np.mean(b_arr)) / pooled)


def safe_pearson(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> tuple[float, float]:
    """Pearson r with NaN and constant-vector guards."""

    frame = pd.DataFrame(
        {
            "x": pd.to_numeric(pd.Series(x), errors="coerce"),
            "y": pd.to_numeric(pd.Series(y), errors="coerce"),
        }
    ).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return np.nan, np.nan
    result = stats.pearsonr(frame["x"], frame["y"])
    return float(result.statistic), float(result.pvalue)


def safe_ttest(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> tuple[float, float]:
    a_arr = pd.to_numeric(pd.Series(a), errors="coerce").dropna().to_numpy(dtype=float)
    b_arr = pd.to_numeric(pd.Series(b), errors="coerce").dropna().to_numpy(dtype=float)
    if len(a_arr) < 2 or len(b_arr) < 2:
        return np.nan, np.nan
    result = stats.ttest_ind(a_arr, b_arr, equal_var=False, nan_policy="omit")
    return float(result.statistic), float(result.pvalue)


def add_behavior_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Add clean behavior-model columns."""

    out = df.copy()
    out["subject"] = out["subject"].astype(str)
    out["load_num"] = pd.to_numeric(out.get("load", np.nan), errors="coerce")
    out["load_cat"] = "load_" + out["load_num"].astype("Int64").astype(str)
    valid = parse_bool_series(out.get("validity", pd.Series(False, index=out.index)))
    out["validity_bool"] = valid
    out["validity_cat"] = np.where(valid, "valid_true", "valid_false")
    out["polarity_cat"] = out.get("polarity", pd.Series("", index=out.index)).astype(str).str.lower()
    out.loc[~out["polarity_cat"].isin(["affirm", "negate"]), "polarity_cat"] = "unknown"
    out["accuracy"] = pd.to_numeric(out.get("accuracy", np.nan), errors="coerce")
    out["response_time"] = pd.to_numeric(out.get("response_time", np.nan), errors="coerce")
    if "usable_behavior_rt" in out.columns:
        out["usable_behavior_rt"] = parse_bool_series(out["usable_behavior_rt"])
    else:
        out["usable_behavior_rt"] = out["response_time"].notna()
    return out


def summarize_projected_behavior(
    projected_test: pd.DataFrame,
    run_name: str,
    train_task: str,
    test_task: str,
    n_factors: int,
) -> pd.DataFrame:
    """Descriptive behavior associations in the held-out task."""

    data = add_behavior_categories(projected_test)
    rt_mask = data["usable_behavior_rt"] & data["response_time"].notna() & data["response_time"].gt(0)
    load_2 = data["load_num"].eq(2)
    load_3 = data["load_num"].eq(3)
    valid_true = data["validity_bool"]
    valid_false = ~data["validity_bool"]
    affirm = data["polarity_cat"].eq("affirm")
    negate = data["polarity_cat"].eq("negate")
    rows: list[dict[str, Any]] = []
    for factor in factor_columns(n_factors):
        corr_rt, p_rt = safe_pearson(data.loc[rt_mask, factor], np.log(data.loc[rt_mask, "response_time"]))
        corr_acc, p_acc = safe_pearson(data[factor], data["accuracy"])
        load_t, load_p = safe_ttest(data.loc[load_3, factor], data.loc[load_2, factor])
        validity_t, validity_p = safe_ttest(data.loc[valid_true, factor], data.loc[valid_false, factor])
        polarity_t, polarity_p = safe_ttest(data.loc[affirm, factor], data.loc[negate, factor])
        rows.append(
            {
                "run_name": run_name,
                "train_task": train_task,
                "test_task": test_task,
                "factor": factor,
                "corr_rt": corr_rt,
                "p_rt": p_rt,
                "corr_accuracy": corr_acc,
                "p_accuracy": p_acc,
                "cohen_d_load": cohen_d(data.loc[load_3, factor], data.loc[load_2, factor]),
                "p_load": load_p,
                "cohen_d_validity": cohen_d(data.loc[valid_true, factor], data.loc[valid_false, factor]),
                "p_validity": validity_p,
                "cohen_d_polarity": cohen_d(data.loc[affirm, factor], data.loc[negate, factor]),
                "p_polarity": polarity_p,
                "mean_factor_load_2": float(pd.to_numeric(data.loc[load_2, factor], errors="coerce").mean()),
                "mean_factor_load_3": float(pd.to_numeric(data.loc[load_3, factor], errors="coerce").mean()),
                "mean_factor_valid_true": float(pd.to_numeric(data.loc[valid_true, factor], errors="coerce").mean()),
                "mean_factor_valid_false": float(pd.to_numeric(data.loc[valid_false, factor], errors="coerce").mean()),
                "mean_factor_affirm": float(pd.to_numeric(data.loc[affirm, factor], errors="coerce").mean()),
                "mean_factor_negate": float(pd.to_numeric(data.loc[negate, factor], errors="coerce").mean()),
            }
        )
    return pd.DataFrame(rows)


def fit_behavior_formula(
    data: pd.DataFrame,
    formula: str,
    family: str,
) -> tuple[Any, str]:
    """Fit held-out behavior model with subject-clustered SE where feasible."""

    if family == "RT":
        fit = smf.ols(formula, data=data).fit()
        try:
            fit = fit.get_robustcov_results(cov_type="cluster", groups=data["subject"])
            return fit, "OLS_clusterSE_subject"
        except Exception as exc:
            return fit, f"OLS_clusterSE_failed: {exc}"

    model = smf.glm(formula, data=data, family=sm.families.Binomial())
    try:
        fit = model.fit(maxiter=200, cov_type="cluster", cov_kwds={"groups": data["subject"]})
        return fit, "GLM_binomial_clusterSE_subject"
    except Exception as exc:
        fit = model.fit(maxiter=200)
        return fit, f"GLM_binomial_clusterSE_failed: {exc}"


def result_series(result: Any, attr: str) -> pd.Series:
    values = getattr(result, attr)
    if isinstance(values, pd.Series):
        return values
    names = getattr(result.model, "exog_names", None)
    return pd.Series(np.asarray(values), index=names)


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return np.nan


def extract_behavior_model_rows(
    result: Any,
    data: pd.DataFrame,
    run_name: str,
    train_task: str,
    test_task: str,
    family: str,
    model_name: str,
    formula: str,
    delta_aic: float,
    notes: str,
) -> pd.DataFrame:
    """Convert a behavior model to tidy term rows."""

    params = result_series(result, "params")
    bse = result_series(result, "bse")
    pvals = result_series(result, "pvalues")
    stat_attr = "tvalues" if hasattr(result, "tvalues") else "zvalues"
    stat_values = result_series(result, stat_attr)
    rows: list[dict[str, Any]] = []
    for term in params.index:
        rows.append(
            {
                "run_name": run_name,
                "train_task": train_task,
                "test_task": test_task,
                "model_family": family,
                "model_name": model_name,
                "formula": formula,
                "n_observations": int(getattr(result, "nobs", len(data))),
                "aic": safe_float(getattr(result, "aic", np.nan)),
                "delta_aic_vs_baseline": delta_aic,
                "term": term,
                "estimate": safe_float(params.get(term, np.nan)),
                "std_error": safe_float(bse.get(term, np.nan)),
                "statistic": safe_float(stat_values.get(term, np.nan)),
                "p_value": safe_float(pvals.get(term, np.nan)),
                "notes": notes,
            }
        )
    return pd.DataFrame(rows)


def run_heldout_behavior_models(
    projected_test: pd.DataFrame,
    run_name: str,
    train_task: str,
    test_task: str,
    n_factors: int,
) -> pd.DataFrame:
    """Fit baseline/factor behavior models in held-out task."""

    data = add_behavior_categories(projected_test)
    factor_terms = " + ".join(factor_columns(n_factors))
    baseline_terms = "C(load_cat) + C(validity_cat) + C(polarity_cat)"
    rows: list[pd.DataFrame] = []

    rt_data = data.loc[data["usable_behavior_rt"] & data["response_time"].notna() & data["response_time"].gt(0)].copy()
    rt_data["log_rt"] = np.log(rt_data["response_time"])
    if len(rt_data) >= 5:
        baseline_formula = f"log_rt ~ {baseline_terms}"
        factor_formula = f"log_rt ~ {factor_terms} + {baseline_terms}"
        baseline, notes = fit_behavior_formula(rt_data, baseline_formula, "RT")
        baseline_aic = safe_float(getattr(baseline, "aic", np.nan))
        rows.append(
            extract_behavior_model_rows(
                baseline,
                rt_data,
                run_name,
                train_task,
                test_task,
                "RT",
                "baseline",
                baseline_formula,
                0.0,
                notes,
            )
        )
        factor_model, factor_notes = fit_behavior_formula(rt_data, factor_formula, "RT")
        rows.append(
            extract_behavior_model_rows(
                factor_model,
                rt_data,
                run_name,
                train_task,
                test_task,
                "RT",
                "factor_model",
                factor_formula,
                safe_float(getattr(factor_model, "aic", np.nan)) - baseline_aic,
                factor_notes,
            )
        )

    acc_data = data.loc[data["accuracy"].isin([0, 1])].copy()
    if len(acc_data) >= 5 and acc_data["accuracy"].nunique() == 2:
        baseline_formula = f"accuracy ~ {baseline_terms}"
        factor_formula = f"accuracy ~ {factor_terms} + {baseline_terms}"
        baseline, notes = fit_behavior_formula(acc_data, baseline_formula, "Accuracy")
        baseline_aic = safe_float(getattr(baseline, "aic", np.nan))
        rows.append(
            extract_behavior_model_rows(
                baseline,
                acc_data,
                run_name,
                train_task,
                test_task,
                "Accuracy",
                "baseline",
                baseline_formula,
                0.0,
                notes,
            )
        )
        factor_model, factor_notes = fit_behavior_formula(acc_data, factor_formula, "Accuracy")
        rows.append(
            extract_behavior_model_rows(
                factor_model,
                acc_data,
                run_name,
                train_task,
                test_task,
                "Accuracy",
                "factor_model",
                factor_formula,
                safe_float(getattr(factor_model, "aic", np.nan)) - baseline_aic,
                factor_notes,
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def permute_within_subject(values: pd.Series, subjects: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Shuffle a behavior vector within subject when possible."""

    out = values.reset_index(drop=True).copy()
    subject_values = subjects.reset_index(drop=True)
    for _, indices in subject_values.groupby(subject_values, sort=False).indices.items():
        idx = np.asarray(indices, dtype=int)
        group_values = out.iloc[idx].to_numpy(copy=True)
        if len(np.unique(group_values.astype(str))) > 1:
            out.iloc[idx] = rng.permutation(group_values)
    return out


def permutation_tests(
    projected_test: pd.DataFrame,
    run_name: str,
    train_task: str,
    test_task: str,
    n_factors: int,
    n_permutations: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Permutation controls for held-out RT and accuracy associations."""

    data = add_behavior_categories(projected_test).reset_index(drop=True)
    rt_mask = data["usable_behavior_rt"] & data["response_time"].notna() & data["response_time"].gt(0)
    acc_mask = data["accuracy"].isin([0, 1])
    rows: list[dict[str, Any]] = []
    for factor in factor_columns(n_factors):
        observed_rt, _ = safe_pearson(data.loc[rt_mask, factor], np.log(data.loc[rt_mask, "response_time"]))
        observed_acc, _ = safe_pearson(data.loc[acc_mask, factor], data.loc[acc_mask, "accuracy"])
        null_rt: list[float] = []
        null_acc: list[float] = []
        for _ in range(max(0, n_permutations)):
            if rt_mask.sum() >= 3:
                rt_values = np.log(data.loc[rt_mask, "response_time"]).reset_index(drop=True)
                rt_subjects = data.loc[rt_mask, "subject"].reset_index(drop=True)
                shuffled_rt = permute_within_subject(rt_values, rt_subjects, rng)
                r_rt, _ = safe_pearson(data.loc[rt_mask, factor].reset_index(drop=True), shuffled_rt)
                if np.isfinite(r_rt):
                    null_rt.append(abs(r_rt))
            if acc_mask.sum() >= 3:
                acc_values = data.loc[acc_mask, "accuracy"].reset_index(drop=True)
                acc_subjects = data.loc[acc_mask, "subject"].reset_index(drop=True)
                shuffled_acc = permute_within_subject(acc_values, acc_subjects, rng)
                r_acc, _ = safe_pearson(data.loc[acc_mask, factor].reset_index(drop=True), shuffled_acc)
                if np.isfinite(r_acc):
                    null_acc.append(abs(r_acc))

        for outcome, observed, null_values in [
            ("rt", observed_rt, null_rt),
            ("accuracy", observed_acc, null_acc),
        ]:
            observed_abs = abs(observed) if np.isfinite(observed) else np.nan
            finite_null = np.asarray(null_values, dtype=float)
            empirical_p = (
                float((np.sum(finite_null >= observed_abs) + 1) / (len(finite_null) + 1))
                if np.isfinite(observed_abs) and len(finite_null)
                else np.nan
            )
            rows.append(
                {
                    "run_name": run_name,
                    "train_task": train_task,
                    "test_task": test_task,
                    "factor": factor,
                    "outcome": outcome,
                    "observed_effect": observed,
                    "permutation_mean": float(np.mean(finite_null)) if len(finite_null) else np.nan,
                    "permutation_sd": float(np.std(finite_null, ddof=0)) if len(finite_null) else np.nan,
                    "empirical_p": empirical_p,
                    "n_permutations": int(len(finite_null)),
                }
            )
    return pd.DataFrame(rows)


def run_direction(
    X: np.ndarray,
    metadata: pd.DataFrame,
    roi_labels: pd.DataFrame,
    roi_cols: list[str],
    train_task: str,
    test_task: str,
    args: argparse.Namespace,
    paths: dict[str, Path],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run one train-task/test-task projection direction."""

    task_canon = metadata["task"].map(canonical_task)
    train_idx = np.where(task_canon.eq(train_task).to_numpy())[0]
    test_idx = np.where(task_canon.eq(test_task).to_numpy())[0]
    if len(train_idx) <= args.n_factors or len(test_idx) == 0:
        raise RuntimeError(f"Not enough rows for direction {train_task} -> {test_task}.")

    X_train_raw = X[train_idx]
    X_test_raw = X[test_idx]
    X_train, X_test, scaler = standardize_train_test(X_train_raw, X_test_raw, args.standardization)
    model = make_model(
        args.model_type,
        args.n_factors,
        args.random_state,
        args.max_iter,
        args.tol,
    )
    model.fit(X_train)
    train_mean = np.mean(X_train, axis=0, keepdims=True)
    train_mse, train_r2 = reconstruction_metrics(model, args.model_type, X_train, train_mean)
    test_mse, test_r2 = reconstruction_metrics(model, args.model_type, X_test, train_mean)
    test_loglik = float(model.score(X_test)) if args.model_type == "factor_analysis" else np.nan

    Z_train = model.transform(X_train)
    Z_test = model.transform(X_test)
    train_meta = metadata.iloc[train_idx].reset_index(drop=True)
    test_meta = metadata.iloc[test_idx].reset_index(drop=True)
    projected_train = make_projected_score_frame(
        train_meta,
        Z_train,
        train_task,
        test_task,
        True,
        args.n_factors,
    )
    projected_test = make_projected_score_frame(
        test_meta,
        Z_test,
        train_task,
        test_task,
        False,
        args.n_factors,
    )
    projected = pd.concat([projected_train, projected_test], ignore_index=True)
    behavior_summary = summarize_projected_behavior(
        projected_test,
        args.run_name,
        train_task,
        test_task,
        args.n_factors,
    )
    behavior_models = run_heldout_behavior_models(
        projected_test,
        args.run_name,
        train_task,
        test_task,
        args.n_factors,
    )
    permutations = permutation_tests(
        projected_test,
        args.run_name,
        train_task,
        test_task,
        args.n_factors,
        args.n_permutations,
        rng,
    )
    loadings = make_loading_frame(
        model,
        roi_labels,
        roi_cols,
        train_task,
        args.model_type,
        args.n_factors,
    )
    file_run_name = output_run_name(args.run_name, args.output_suffix)
    model_path = paths["model_dir"] / f"{file_run_name}_train-{train_task}_test-{test_task}.pkl"
    joblib.dump(
        {
            "run_name": args.run_name,
            "train_task": train_task,
            "test_task": test_task,
            "model_type": args.model_type,
            "n_factors": args.n_factors,
            "standardization": args.standardization,
            "scaler": scaler,
            "model": model,
            "roi_cols": roi_cols,
        },
        model_path,
    )

    metrics = {
        "run_name": args.run_name,
        "model_type": args.model_type,
        "n_factors": args.n_factors,
        "train_task": train_task,
        "test_task": test_task,
        "n_train_trials": int(len(train_idx)),
        "n_test_trials": int(len(test_idx)),
        "train_reconstruction_mse": train_mse,
        "test_reconstruction_mse": test_mse,
        "train_reconstruction_r2": train_r2,
        "test_reconstruction_r2": test_r2,
        "test_log_likelihood": test_loglik,
        "notes": "scaler fit on train task only" if args.standardization == "fold_zscore" else "no standardization",
    }
    return {
        "metrics": metrics,
        "projected": projected,
        "behavior_summary": behavior_summary,
        "behavior_models": behavior_models,
        "permutations": permutations,
        "loadings": loadings,
    }


def plot_reconstruction(metrics: pd.DataFrame, path: Path) -> None:
    """Plot train/test reconstruction MSE by direction."""

    if metrics.empty:
        return
    labels = metrics["train_task"] + "->" + metrics["test_task"]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - width / 2, metrics["train_reconstruction_mse"], width, label="Train")
    ax.bar(x + width / 2, metrics["test_reconstruction_mse"], width, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Reconstruction MSE")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_rt_correlations(behavior: pd.DataFrame, path: Path) -> None:
    """Plot held-out RT correlations by factor and direction."""

    if behavior.empty:
        return
    data = behavior.copy()
    data["label"] = data["train_task"] + "->" + data["test_task"] + "_" + data["factor"]
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(max(8, len(data) * 0.6), 4.5))
    ax.bar(x, data["corr_rt"])
    ax.axhline(0, color="0.2", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(data["label"], rotation=45, ha="right")
    ax.set_ylabel("Held-out corr(log RT, factor)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_scores_by_condition(projected_scores: pd.DataFrame, n_factors: int, path: Path) -> None:
    """Plot held-out factor scores by load condition."""

    data = projected_scores[projected_scores["is_test"].astype(bool)].copy()
    if data.empty:
        return
    factor = "factor_02" if n_factors >= 2 else "factor_01"
    data["direction"] = data["train_task"] + "->" + data["test_task"]
    data["load_label"] = "load_" + pd.to_numeric(data.get("load", np.nan), errors="coerce").astype("Int64").astype(str)
    groups: list[pd.Series] = []
    labels: list[str] = []
    for (direction, load_label), group in data.groupby(["direction", "load_label"], sort=False):
        groups.append(pd.to_numeric(group[factor], errors="coerce").dropna())
        labels.append(f"{direction}\n{load_label}")
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(max(8, len(groups) * 1.1), 4.5))
    ax.boxplot(groups, tick_labels=labels, showfliers=False)
    ax.set_ylabel(f"{factor} score")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def make_manifest(
    args: argparse.Namespace,
    counts: dict[str, int],
    metrics: pd.DataFrame,
    paths: dict[str, Path],
) -> pd.DataFrame:
    """Record run details."""

    return pd.DataFrame(
        [
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "run_name": args.run_name,
                "roi_matrix": str(resolve_path(args.roi_matrix)),
                "metadata": str(resolve_path(args.metadata)),
                "roi_labels": str(resolve_path(args.roi_labels)),
                "filters_applied": json.dumps(
                    {
                        "exclude_roi_outliers": args.exclude_roi_outliers,
                        "keep_correct_and_incorrect": True,
                        "keep_missing_rt_for_neural_metrics": True,
                    },
                    sort_keys=True,
                ),
                "rows_before_filtering": counts["rows_before_filtering"],
                "rows_after_filtering": counts["rows_after_filtering"],
                "n_roi_outlier_excluded": counts["n_roi_outlier_excluded"],
                "train_test_trials": metrics[
                    ["train_task", "test_task", "n_train_trials", "n_test_trials"]
                ].to_json(orient="records"),
                "scaler_method": args.standardization,
                "model_type": args.model_type,
                "n_factors": args.n_factors,
                "random_state": args.random_state,
                "known_missing_run_note": KNOWN_MISSING_RUN,
                "outputs": json.dumps(
                    {key: str(value) for key, value in paths.items() if key != "model_dir"},
                    sort_keys=True,
                ),
            }
        ]
    )


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.n_factors < 1:
        raise SystemExit("ERROR: --n-factors must be >= 1.")

    out_dir = resolve_path(args.out_dir)
    fig_dir = resolve_path(args.fig_dir)
    model_out_dir = resolve_path(args.model_out_dir)
    file_run_name = output_run_name(args.run_name, args.output_suffix)
    paths = output_paths(out_dir, fig_dir, model_out_dir, args.run_name, args.output_suffix)
    ensure_outputs(paths, file_run_name, args.overwrite)

    roi_df, metadata, roi_labels, roi_cols = load_inputs(args)
    X, meta, counts = prepare_dataset(roi_df, metadata, roi_cols, args.exclude_roi_outliers)
    rng = np.random.default_rng(args.random_state)

    directions = [
        ("Syllogisms", "Transitive"),
        ("Transitive", "Syllogisms"),
    ]
    results = [
        run_direction(
            X,
            meta,
            roi_labels,
            roi_cols,
            train_task,
            test_task,
            args,
            paths,
            rng,
        )
        for train_task, test_task in directions
    ]

    metrics = pd.DataFrame([result["metrics"] for result in results])
    projected_scores = pd.concat([result["projected"] for result in results], ignore_index=True)
    behavior = pd.concat([result["behavior_summary"] for result in results], ignore_index=True)
    behavior_models = pd.concat([result["behavior_models"] for result in results], ignore_index=True)
    permutation = pd.concat([result["permutations"] for result in results], ignore_index=True)
    loadings = pd.concat([result["loadings"] for result in results], ignore_index=True)

    metrics.to_csv(paths["metrics"], index=False)
    behavior.to_csv(paths["projected_behavior"], index=False)
    behavior_models.to_csv(paths["behavior_models"], index=False)
    permutation.to_csv(paths["permutation"], index=False)
    projected_scores.to_csv(paths["projected_scores"], index=False)
    loadings.to_csv(paths["loadings"], index=False)
    manifest = make_manifest(args, counts, metrics, paths)
    manifest.to_csv(paths["manifest"], index=False)

    plot_reconstruction(metrics, paths["reconstruction_fig"])
    plot_rt_correlations(behavior, paths["rt_corr_fig"])
    plot_scores_by_condition(projected_scores, args.n_factors, paths["condition_fig"])

    print(f"Run name: {args.run_name}")
    print(f"Model type: {args.model_type}")
    print(f"n_factors: {args.n_factors}")
    print(f"Rows after filters: {counts['rows_after_filtering']}")
    print(f"Wrote metrics to {paths['metrics']}")
    print(f"Wrote projected behavior to {paths['projected_behavior']}")
    print(f"Wrote behavior models to {paths['behavior_models']}")
    print(f"Wrote permutation tests to {paths['permutation']}")
    print(f"Wrote projected scores to {paths['projected_scores']}")
    print(f"Wrote loadings to {paths['loadings']}")
    print(f"Wrote manifest to {paths['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
