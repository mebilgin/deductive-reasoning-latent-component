#!/usr/bin/env python3
"""Primary FA/pPCA latent factor modeling pipeline.

This script fits sklearn FactorAnalysis and PCA models to trial-wise Schaefer100
ROI beta vectors. It is QC-aware but conservative by default: no trials or
subject-task cells are excluded unless explicit CLI flags are passed.
Cross-validation uses fold-aware standardization by default.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import FactorAnalysis, PCA

from utils_standardization import (
    apply_scaler,
    fit_scaler_train_only,
    get_roi_columns,
    make_cv_splits,
    standardize_within_groups,
)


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
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "derivatives" / "latent_models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
DEFAULT_N_FACTORS = (1, 2, 3, 4, 5, 6, 8, 10)
DEFAULT_RANDOM_STATE = 42
KNOWN_MISSING_RUN = "sub-1026/Syllogisms/run-01"

MODEL_TYPES = ("factor_analysis", "pca", "both")
SPLIT_TYPES = ("leave_run_out", "leave_subject_out", "leave_task_out")
STANDARDIZATION_OPTIONS = ("fold_zscore", "within_subject_run", "none", "global")
METADATA_SCORE_COLUMNS = (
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
    "roi_outlier",
    "behavior_low_accuracy_subject_task",
    "behavior_high_missing_rt_subject_task",
)
REQUIRED_SELECTION_COLUMNS = (
    "run_name",
    "model_type",
    "n_factors",
    "split_type",
    "standardization",
    "n_trials_used",
    "n_rois",
    "n_folds",
    "n_failed_folds",
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the latent factor pipeline."""

    parser = argparse.ArgumentParser(
        description=(
            "Fit primary FA/pPCA latent factor models on trial-wise ROI beta vectors "
            "with QC/sensitivity filters and fold-aware validation."
        )
    )
    parser.add_argument(
        "--roi-matrix",
        type=Path,
        default=DEFAULT_ROI_MATRIX,
        help=f"Wide ROI beta matrix CSV. Default: {DEFAULT_ROI_MATRIX}",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
        help=f"QC metadata aligned to ROI rows. Default: {DEFAULT_METADATA}",
    )
    parser.add_argument(
        "--roi-labels",
        type=Path,
        default=DEFAULT_ROI_LABELS,
        help=f"ROI labels table. Default: {DEFAULT_ROI_LABELS}",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory for scores/loadings/models. Default: {DEFAULT_OUT_DIR}",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Directory for model-selection tables. Default: {DEFAULT_RESULTS_DIR}",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help=f"Directory for diagnostic figures. Default: {DEFAULT_FIGURES_DIR}",
    )
    parser.add_argument(
        "--model-type",
        choices=MODEL_TYPES,
        default="both",
        help="Model family to fit. Default: both.",
    )
    parser.add_argument(
        "--n-factors",
        type=int,
        nargs="+",
        default=list(DEFAULT_N_FACTORS),
        help="Latent dimensionalities to fit. Default: 1 2 3 4 5 6 8 10.",
    )
    parser.add_argument(
        "--split-type",
        choices=SPLIT_TYPES,
        default="leave_run_out",
        help="Cross-validation split type. Default: leave_run_out.",
    )
    parser.add_argument(
        "--standardization",
        choices=STANDARDIZATION_OPTIONS,
        default="fold_zscore",
        help="Standardization strategy. Default: fold_zscore.",
    )
    parser.add_argument(
        "--exclude-roi-outliers",
        action="store_true",
        help="Exclude trials with roi_outlier == True.",
    )
    parser.add_argument(
        "--correct-only",
        action="store_true",
        help="Keep only trials where accuracy == 1.",
    )
    parser.add_argument(
        "--exclude-low-accuracy-subject-task",
        action="store_true",
        help="Exclude subject-task cells flagged as low accuracy.",
    )
    parser.add_argument(
        "--exclude-high-missing-rt-subject-task",
        action="store_true",
        help="Exclude subject-task cells flagged as high missing RT.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run name used in output filenames and manifest.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help=f"Random seed. Default: {DEFAULT_RANDOM_STATE}.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs for the same run_name.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=1000,
        help="Maximum EM iterations for FactorAnalysis. Default: 1000.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.01,
        help="Stopping tolerance for FactorAnalysis. Default: 0.01.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print planned work without fitting.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print model/fold progress messages.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def sanitize_run_name(value: str | None, args: argparse.Namespace) -> str:
    """Create a stable run name when the user does not provide one."""

    if value:
        raw = value
    else:
        filters = []
        if args.exclude_roi_outliers:
            filters.append("no_roi_outliers")
        if args.correct_only:
            filters.append("correct_only")
        if args.exclude_low_accuracy_subject_task:
            filters.append("no_lowacc")
        if args.exclude_high_missing_rt_subject_task:
            filters.append("no_highmissrt")
        filter_part = "_".join(filters) if filters else "all_trials"
        raw = f"{args.model_type}_{args.split_type}_{args.standardization}_{filter_part}"

    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_")
    return clean or "factor_model_run"


def model_types_to_fit(model_type: str) -> list[str]:
    if model_type == "both":
        return ["factor_analysis", "pca"]
    return [model_type]


def load_inputs(
    roi_matrix: Path,
    metadata_path: Path,
    roi_labels_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Load ROI matrix, QC metadata, ROI labels, and detect ROI columns."""

    if not roi_matrix.is_file():
        raise SystemExit(f"ERROR: ROI matrix not found: {roi_matrix}")
    if not metadata_path.is_file():
        raise SystemExit(f"ERROR: metadata not found: {metadata_path}")
    if not roi_labels_path.is_file():
        raise SystemExit(f"ERROR: ROI labels not found: {roi_labels_path}")

    roi_df = pd.read_csv(roi_matrix)
    metadata = pd.read_csv(metadata_path)
    roi_labels = pd.read_csv(roi_labels_path)
    roi_cols = get_roi_columns(roi_df)

    if len(roi_df) != len(metadata):
        raise SystemExit(
            f"ERROR: ROI rows ({len(roi_df)}) do not match metadata rows ({len(metadata)})"
        )
    if len(roi_cols) == 0:
        raise SystemExit("ERROR: no ROI columns matching roi_XXX were found.")
    if len(roi_cols) != 100:
        logging.warning("Expected 100 ROI columns, found %s", len(roi_cols))
    if len(roi_labels) != len(roi_cols):
        logging.warning(
            "ROI label rows (%s) do not match ROI columns (%s)",
            len(roi_labels),
            len(roi_cols),
        )

    metadata = metadata.copy()
    for column in ["subject", "task", "run"]:
        if column not in metadata.columns:
            raise SystemExit(f"ERROR: metadata missing required column: {column}")
        metadata[column] = metadata[column].astype(str)
    metadata["run"] = metadata["run"].str.zfill(2)
    return roi_df, metadata, roi_labels, roi_cols


def bool_column(metadata: pd.DataFrame, column: str) -> pd.Series:
    """Parse a metadata flag column as boolean, defaulting to False when absent."""

    if column not in metadata.columns:
        logging.warning("Metadata flag column is missing: %s", column)
        return pd.Series(False, index=metadata.index)
    series = metadata[column]
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def apply_filters(metadata: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.Series, dict[str, int]]:
    """Apply only user-requested sensitivity filters and summarize their impact."""

    include = pd.Series(True, index=metadata.index)
    roi_outlier = bool_column(metadata, "roi_outlier")
    low_accuracy = bool_column(metadata, "behavior_low_accuracy_subject_task")
    high_missing_rt = bool_column(metadata, "behavior_high_missing_rt_subject_task")
    accuracy = (
        pd.to_numeric(metadata["accuracy"], errors="coerce")
        if "accuracy" in metadata.columns
        else pd.Series(np.nan, index=metadata.index)
    )

    if args.exclude_roi_outliers:
        include &= ~roi_outlier
    if args.correct_only:
        include &= accuracy.eq(1)
    if args.exclude_low_accuracy_subject_task:
        include &= ~low_accuracy
    if args.exclude_high_missing_rt_subject_task:
        include &= ~high_missing_rt

    low_cells = metadata.loc[low_accuracy, ["subject", "task"]].drop_duplicates()
    high_cells = metadata.loc[high_missing_rt, ["subject", "task"]].drop_duplicates()
    counts = {
        "n_rows_before_filtering": int(len(metadata)),
        "n_rows_after_filtering": int(include.sum()),
        "n_trials_used": int(include.sum()),
        "n_roi_outlier_excluded": int((roi_outlier & ~include).sum())
        if args.exclude_roi_outliers
        else 0,
        "n_low_accuracy_cells_excluded": int(len(low_cells))
        if args.exclude_low_accuracy_subject_task
        else 0,
        "n_high_missing_rt_cells_excluded": int(len(high_cells))
        if args.exclude_high_missing_rt_subject_task
        else 0,
        "n_correct_only_trials_used": int((include & accuracy.eq(1)).sum())
        if args.correct_only
        else 0,
        "n_available_roi_outlier_trials": int(roi_outlier.sum()),
        "n_available_low_accuracy_subject_task_cells": int(len(low_cells)),
        "n_available_high_missing_rt_subject_task_cells": int(len(high_cells)),
        "n_available_correct_trials": int(accuracy.eq(1).sum()),
    }
    return include, counts


def validate_n_factors(n_factors: list[int], n_samples: int, n_features: int) -> list[int]:
    """Check and sort latent dimensionalities."""

    cleaned = sorted(set(int(k) for k in n_factors))
    if any(k < 1 for k in cleaned):
        raise SystemExit(f"ERROR: n-factors must all be >= 1, got {cleaned}")
    too_large = [k for k in cleaned if k >= min(n_samples, n_features)]
    if too_large:
        raise SystemExit(
            f"ERROR: n-factors must be smaller than min(n_samples, n_rois); got {too_large}"
        )
    return cleaned


def make_model(
    model_type: str,
    n_factors: int,
    args: argparse.Namespace,
    seed_offset: int = 0,
) -> FactorAnalysis | PCA:
    """Instantiate one sklearn latent model."""

    if model_type == "factor_analysis":
        return FactorAnalysis(
            n_components=n_factors,
            max_iter=args.max_iter,
            tol=args.tol,
            random_state=args.random_state + seed_offset,
            svd_method="randomized",
        )
    if model_type == "pca":
        return PCA(
            n_components=n_factors,
            svd_solver="full",
            random_state=args.random_state + seed_offset,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def reconstruct(model: FactorAnalysis | PCA, model_type: str, X: np.ndarray) -> np.ndarray:
    """Reconstruct X from the fitted latent representation."""

    if model_type == "factor_analysis":
        Z = model.transform(X)
        return Z @ model.components_ + model.mean_
    if model_type == "pca":
        return model.inverse_transform(model.transform(X))
    raise ValueError(f"Unsupported model_type: {model_type}")


def reconstruction_metrics(
    model: FactorAnalysis | PCA,
    model_type: str,
    X: np.ndarray,
    baseline_mean: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute reconstruction MSE and R2."""

    X_hat = reconstruct(model, model_type, X)
    residual = X - X_hat
    sse = float(np.sum(residual**2))
    if baseline_mean is None:
        baseline_mean = np.mean(X, axis=0, keepdims=True)
    centered = X - baseline_mean
    sst = float(np.sum(centered**2))
    mse = float(np.mean(residual**2))
    r2 = np.nan if sst <= 1e-12 else 1.0 - sse / sst
    return mse, float(r2)


def fit_final_standardization(
    X: np.ndarray,
    metadata: pd.DataFrame,
    roi_cols: list[str],
    standardization: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Prepare full filtered data for final all-row model fitting."""

    X = np.asarray(X, dtype=float)
    if standardization in {"fold_zscore", "global"}:
        scaler = fit_scaler_train_only(X, method="zscore")
        return apply_scaler(X, scaler), {"kind": "zscore", **scaler}
    if standardization == "none":
        scaler = fit_scaler_train_only(X, method="none")
        return apply_scaler(X, scaler), {"kind": "none"}
    if standardization == "within_subject_run":
        frame = metadata.loc[:, ["subject", "task", "run"]].reset_index(drop=True).copy()
        for idx, roi_col in enumerate(roi_cols):
            frame[roi_col] = X[:, idx]
        standardized = standardize_within_groups(frame, roi_cols, ["subject", "task", "run"])
        return standardized.loc[:, roi_cols].to_numpy(dtype=float), {
            "kind": "within_subject_task_run",
        }
    raise ValueError(f"Unsupported standardization: {standardization}")


def standardize_fold(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    metadata_train: pd.DataFrame,
    metadata_test: pd.DataFrame,
    roi_cols: list[str],
    args: argparse.Namespace,
    global_scaler: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Apply fold-safe standardization for one CV fold."""

    if args.standardization == "fold_zscore":
        scaler = fit_scaler_train_only(X_train_raw, method="zscore")
        return apply_scaler(X_train_raw, scaler), apply_scaler(X_test_raw, scaler), "fold_zscore"
    if args.standardization == "none":
        scaler = fit_scaler_train_only(X_train_raw, method="none")
        return apply_scaler(X_train_raw, scaler), apply_scaler(X_test_raw, scaler), "none"
    if args.standardization == "global":
        if global_scaler is None:
            raise ValueError("global_scaler is required when standardization=global")
        return apply_scaler(X_train_raw, global_scaler), apply_scaler(X_test_raw, global_scaler), "global"
    if args.standardization == "within_subject_run":
        scaler = fit_scaler_train_only(X_train_raw, method="zscore")
        return (
            apply_scaler(X_train_raw, scaler),
            apply_scaler(X_test_raw, scaler),
            "fold_zscore_for_validation_due_to_within_subject_run_leakage_risk",
        )
    raise ValueError(f"Unsupported standardization: {args.standardization}")


def cross_validate(
    X_raw: np.ndarray,
    metadata: pd.DataFrame,
    roi_cols: list[str],
    model_type: str,
    n_factors: int,
    args: argparse.Namespace,
    global_scaler: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run cross-validation for one model family and factor count."""

    folds = make_cv_splits(metadata, args.split_type)
    test_mse: list[float] = []
    test_r2: list[float] = []
    train_mse: list[float] = []
    train_r2: list[float] = []
    test_loglik: list[float] = []
    failed = 0
    validation_standardizations: set[str] = set()

    for fold_number, fold in enumerate(folds, start=1):
        try:
            if len(fold.train_idx) <= n_factors or len(fold.test_idx) == 0:
                failed += 1
                continue
            train_meta = metadata.iloc[fold.train_idx].reset_index(drop=True)
            test_meta = metadata.iloc[fold.test_idx].reset_index(drop=True)
            X_train, X_test, validation_standardization = standardize_fold(
                X_raw[fold.train_idx],
                X_raw[fold.test_idx],
                train_meta,
                test_meta,
                roi_cols,
                args,
                global_scaler,
            )
            validation_standardizations.add(validation_standardization)
            model = make_model(model_type, n_factors, args, seed_offset=fold_number)
            model.fit(X_train)

            train_mean = np.mean(X_train, axis=0, keepdims=True)
            fold_train_mse, fold_train_r2 = reconstruction_metrics(
                model,
                model_type,
                X_train,
                baseline_mean=train_mean,
            )
            fold_test_mse, fold_test_r2 = reconstruction_metrics(
                model,
                model_type,
                X_test,
                baseline_mean=train_mean,
            )
            train_mse.append(fold_train_mse)
            train_r2.append(fold_train_r2)
            test_mse.append(fold_test_mse)
            test_r2.append(fold_test_r2)

            if model_type == "factor_analysis":
                test_loglik.append(float(model.score(X_test)))
        except Exception as exc:
            failed += 1
            logging.warning(
                "Fold failed for %s k=%s fold=%s: %s",
                model_type,
                n_factors,
                fold.label,
                exc,
            )

    return {
        "mean_test_reconstruction_mse": mean_or_nan(test_mse),
        "sd_test_reconstruction_mse": sd_or_nan(test_mse),
        "mean_test_reconstruction_r2": mean_or_nan(test_r2),
        "sd_test_reconstruction_r2": sd_or_nan(test_r2),
        "mean_train_reconstruction_mse": mean_or_nan(train_mse),
        "mean_train_reconstruction_r2": mean_or_nan(train_r2),
        "mean_test_log_likelihood": mean_or_nan(test_loglik) if model_type == "factor_analysis" else np.nan,
        "sd_test_log_likelihood": sd_or_nan(test_loglik) if model_type == "factor_analysis" else np.nan,
        "n_folds": len(folds),
        "n_failed_folds": failed,
        "validation_standardization": ";".join(sorted(validation_standardizations)),
    }


def mean_or_nan(values: list[float]) -> float:
    return float(np.nanmean(values)) if values else np.nan


def sd_or_nan(values: list[float]) -> float:
    return float(np.nanstd(values, ddof=0)) if values else np.nan


def metadata_counts(metadata: pd.DataFrame) -> dict[str, int]:
    return {
        "n_subjects": int(metadata["subject"].nunique()),
        "n_tasks": int(metadata["task"].nunique()),
        "n_subject_task_run_combinations": int(
            metadata[["subject", "task", "run"]].drop_duplicates().shape[0]
        ),
    }


def fit_all_models(
    X_raw: np.ndarray,
    X_full: np.ndarray,
    metadata: pd.DataFrame,
    roi_cols: list[str],
    model_types: list[str],
    n_factors: list[int],
    args: argparse.Namespace,
    run_name: str,
    filter_counts: dict[str, int],
    global_scaler: dict[str, Any] | None,
) -> tuple[pd.DataFrame, dict[tuple[str, int], FactorAnalysis | PCA], dict[tuple[str, int], dict[str, Any]]]:
    """Fit final models and collect CV metrics."""

    rows: list[dict[str, Any]] = []
    models: dict[tuple[str, int], FactorAnalysis | PCA] = {}
    extra_info: dict[tuple[str, int], dict[str, Any]] = {}
    counts = metadata_counts(metadata)

    for model_type in model_types:
        for k in n_factors:
            logging.info("Fitting %s k=%s", model_type, k)
            cv = cross_validate(X_raw, metadata, roi_cols, model_type, k, args, global_scaler)
            model = make_model(model_type, k, args)
            model.fit(X_full)
            full_mse, full_r2 = reconstruction_metrics(model, model_type, X_full)
            row = {
                "run_name": run_name,
                "model_type": model_type,
                "n_factors": k,
                "split_type": args.split_type,
                "standardization": args.standardization,
                "exclude_roi_outliers": args.exclude_roi_outliers,
                "correct_only": args.correct_only,
                "exclude_low_accuracy_subject_task": args.exclude_low_accuracy_subject_task,
                "exclude_high_missing_rt_subject_task": args.exclude_high_missing_rt_subject_task,
                "n_trials_used": len(metadata),
                "n_rois": X_raw.shape[1],
                **counts,
                "n_roi_outlier_excluded": filter_counts["n_roi_outlier_excluded"],
                "n_low_accuracy_cells_excluded": filter_counts["n_low_accuracy_cells_excluded"],
                "n_high_missing_rt_cells_excluded": filter_counts["n_high_missing_rt_cells_excluded"],
                "n_correct_only_trials_used": filter_counts["n_correct_only_trials_used"],
                "full_data_reconstruction_mse": full_mse,
                "full_data_reconstruction_r2": full_r2,
                **{key: value for key, value in cv.items() if key != "validation_standardization"},
                "notes": cv.get("validation_standardization", ""),
            }
            rows.append(row)
            models[(model_type, k)] = model
            extra_info[(model_type, k)] = {
                "full_data_reconstruction_mse": full_mse,
                "full_data_reconstruction_r2": full_r2,
                "validation_standardization": cv.get("validation_standardization", ""),
            }
            if model_type == "pca":
                extra_info[(model_type, k)]["explained_variance_ratio_sum"] = float(
                    np.sum(model.explained_variance_ratio_)
                )

    return pd.DataFrame(rows), models, extra_info


def score_columns(metadata: pd.DataFrame) -> list[str]:
    return [column for column in METADATA_SCORE_COLUMNS if column in metadata.columns]


def make_factor_scores(
    X_full: np.ndarray,
    metadata: pd.DataFrame,
    models: dict[tuple[str, int], FactorAnalysis | PCA],
    max_k: int,
) -> pd.DataFrame:
    """Create a long factor-score table for all final models."""

    frames: list[pd.DataFrame] = []
    factor_cols = [f"factor_{idx:02d}" for idx in range(1, max_k + 1)]
    base_cols = score_columns(metadata)
    for (model_type, k), model in models.items():
        scores = model.transform(X_full)
        frame = metadata.loc[:, base_cols].copy()
        frame.insert(0, "model_type", model_type)
        frame.insert(1, "n_factors", k)
        for column in factor_cols:
            frame[column] = np.nan
        for idx in range(k):
            frame[f"factor_{idx + 1:02d}"] = scores[:, idx]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def make_factor_loadings(
    roi_labels: pd.DataFrame,
    models: dict[tuple[str, int], FactorAnalysis | PCA],
    max_k: int,
) -> pd.DataFrame:
    """Create a long ROI x factor loading table for all final models."""

    labels = roi_labels.copy()
    if "column" not in labels.columns:
        labels["column"] = [f"roi_{idx:03d}" for idx in range(1, len(labels) + 1)]
    if "roi_label" not in labels.columns:
        labels["roi_label"] = labels["column"]

    factor_cols = [f"factor_{idx:02d}" for idx in range(1, max_k + 1)]
    frames: list[pd.DataFrame] = []
    for (model_type, k), model in models.items():
        loading_matrix = model.components_.T
        frame = pd.DataFrame(
            {
                "model_type": model_type,
                "n_factors": k,
                "roi": labels["column"].to_numpy(),
                "roi_label": labels["roi_label"].to_numpy(),
            }
        )
        for column in factor_cols:
            frame[column] = np.nan
        for idx in range(k):
            frame[f"factor_{idx + 1:02d}"] = loading_matrix[:, idx]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def package_versions() -> dict[str, str]:
    return {
        "python": ".".join(map(str, __import__("sys").version_info[:3])),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }


def make_manifest(
    args: argparse.Namespace,
    run_name: str,
    roi_matrix: Path,
    metadata: Path,
    roi_labels: Path,
    out_dir: Path,
    results_dir: Path,
    n_before: int,
    n_after: int,
    n_rois: int,
    n_factors: list[int],
    model_types: list[str],
    warnings_list: list[str],
) -> pd.DataFrame:
    """Record reproducibility metadata for the model run."""

    return pd.DataFrame(
        [
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "run_name": run_name,
                "roi_matrix": str(roi_matrix),
                "metadata": str(metadata),
                "roi_labels": str(roi_labels),
                "out_dir": str(out_dir),
                "results_dir": str(results_dir),
                "cli_arguments": json.dumps(vars(args), default=str, sort_keys=True),
                "package_versions": json.dumps(package_versions(), sort_keys=True),
                "random_state": args.random_state,
                "model_type": " ".join(model_types),
                "n_factors": " ".join(str(k) for k in n_factors),
                "split_type": args.split_type,
                "standardization": args.standardization,
                "exclude_roi_outliers": args.exclude_roi_outliers,
                "correct_only": args.correct_only,
                "exclude_low_accuracy_subject_task": args.exclude_low_accuracy_subject_task,
                "exclude_high_missing_rt_subject_task": args.exclude_high_missing_rt_subject_task,
                "n_rows_before_filtering": n_before,
                "n_rows_after_filtering": n_after,
                "n_rois": n_rois,
                "known_missing_run_note": KNOWN_MISSING_RUN,
                "warnings": " | ".join(warnings_list),
            }
        ]
    )


def ensure_outputs_can_be_written(
    run_name: str,
    out_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    model_types: list[str],
    n_factors: list[int],
    overwrite: bool,
) -> None:
    """Prevent accidental overwrites of run-specific outputs."""

    if overwrite:
        remove_existing_run_outputs(run_name, out_dir, results_dir, figures_dir)

    run_specific = run_specific_output_paths(
        run_name,
        out_dir,
        results_dir,
        figures_dir,
    )
    run_specific.extend(
        out_dir / "models" / f"{run_name}_{model_type}_k{k}.pkl"
        for model_type in model_types
        for k in n_factors
    )
    existing = [path for path in unique_paths(run_specific) if path.exists()]

    for table_path in [
        results_dir / "factor_model_selection.csv",
        results_dir / "factor_model_selection_all_runs.csv",
        results_dir / "factor_model_run_manifest.csv",
    ]:
        if table_contains_run(table_path, run_name):
            existing.append(table_path)

    if existing and not overwrite:
        existing_text = "\n".join(str(path) for path in unique_paths(existing))
        raise SystemExit(
            f"ERROR: outputs for run_name='{run_name}' already exist. "
            "Pass --overwrite to replace this run.\n"
            + existing_text
        )


def run_specific_output_paths(
    run_name: str,
    out_dir: Path,
    results_dir: Path,
    figures_dir: Path,
) -> list[Path]:
    """Return run-specific output paths and existing globbed artifacts."""

    paths: list[Path] = [
        out_dir / f"factor_scores_{run_name}.csv",
        out_dir / f"factor_loadings_{run_name}.csv",
        results_dir / f"factor_model_selection_{run_name}.csv",
        results_dir / f"factor_model_run_manifest_{run_name}.csv",
        figures_dir / f"factor_model_selection_mse_{run_name}.png",
        figures_dir / f"factor_model_selection_r2_{run_name}.png",
        figures_dir / f"factor_model_selection_loglik_{run_name}.png",
    ]
    paths.extend((out_dir / "models").glob(f"{run_name}_*.pkl"))
    paths.extend(figures_dir.glob(f"factor_model_selection_*_{run_name}.png"))
    return unique_paths(paths)


def unique_paths(paths: list[Path]) -> list[Path]:
    """Deduplicate paths while preserving order."""

    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def remove_existing_run_outputs(
    run_name: str,
    out_dir: Path,
    results_dir: Path,
    figures_dir: Path,
) -> None:
    """Delete run-specific files so --overwrite truly replaces that run."""

    for path in run_specific_output_paths(run_name, out_dir, results_dir, figures_dir):
        if path.is_file():
            path.unlink()


def table_contains_run(path: Path, run_name: str) -> bool:
    """Check whether a CSV table already contains run_name."""

    if not path.exists():
        return False
    try:
        table = pd.read_csv(path, usecols=["run_name"])
    except Exception:
        return False
    return run_name in set(table["run_name"].dropna().astype(str))


def clean_selection_table(table: pd.DataFrame, source: str = "selection table") -> pd.DataFrame:
    """Remove malformed model-selection rows before appending or saving."""

    cleaned = table.copy()
    for column in REQUIRED_SELECTION_COLUMNS:
        if column not in cleaned.columns:
            cleaned[column] = np.nan

    string_required = ("run_name", "model_type", "split_type", "standardization")
    for column in string_required:
        text = cleaned[column].astype(str).str.strip()
        missing_text = text.eq("") | text.str.lower().isin({"nan", "none", "null"})
        cleaned.loc[missing_text, column] = np.nan

    integer_required = ("n_factors", "n_trials_used", "n_rois", "n_folds", "n_failed_folds")
    for column in integer_required:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    before = len(cleaned)
    cleaned = cleaned.dropna(subset=list(REQUIRED_SELECTION_COLUMNS)).copy()
    for column in integer_required:
        cleaned[column] = cleaned[column].astype(int)
    dropped = before - len(cleaned)
    if dropped:
        logging.warning("Dropped %s malformed rows from %s", dropped, source)
    return cleaned


def validate_selection_rows(table: pd.DataFrame, context: str) -> None:
    """Fail fast if required model-selection fields are missing."""

    missing_columns = [column for column in REQUIRED_SELECTION_COLUMNS if column not in table.columns]
    if missing_columns:
        raise SystemExit(
            f"ERROR: {context} is missing required columns: {', '.join(missing_columns)}"
        )

    checked = table.copy()
    string_required = ("run_name", "model_type", "split_type", "standardization")
    for column in string_required:
        text = checked[column].astype(str).str.strip()
        checked.loc[text.eq("") | text.str.lower().isin({"nan", "none", "null"}), column] = np.nan
    for column in ("n_factors", "n_trials_used", "n_rois", "n_folds", "n_failed_folds"):
        checked[column] = pd.to_numeric(checked[column], errors="coerce")

    malformed = checked.loc[checked.loc[:, list(REQUIRED_SELECTION_COLUMNS)].isna().any(axis=1)]
    if not malformed.empty:
        preview = malformed.loc[:, list(REQUIRED_SELECTION_COLUMNS)].head(5).to_dict(orient="records")
        raise SystemExit(
            f"ERROR: {context} has malformed model-selection rows before saving: {preview}"
        )


def read_clean_selection_sources(paths: list[Path], columns: list[str]) -> pd.DataFrame:
    """Read existing selection tables, drop malformed rows, and align schema."""

    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            continue
        table = pd.read_csv(path)
        table = table.reindex(columns=columns)
        table = clean_selection_table(table, source=str(path))
        frames.append(table)
    if not frames:
        return pd.DataFrame(columns=columns)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.drop_duplicates(ignore_index=True)
    return clean_selection_table(combined, source="existing selection tables")


def write_selection_tables(
    selection: pd.DataFrame,
    results_dir: Path,
    run_name: str,
    overwrite: bool,
) -> dict[str, Path]:
    """Write run-specific and combined clean model-selection tables."""

    validate_selection_rows(selection, "current run selection")
    results_dir.mkdir(parents=True, exist_ok=True)
    run_path = results_dir / f"factor_model_selection_{run_name}.csv"
    all_runs_path = results_dir / "factor_model_selection_all_runs.csv"
    legacy_path = results_dir / "factor_model_selection.csv"

    selection.to_csv(run_path, index=False)

    existing = read_clean_selection_sources(
        [all_runs_path, legacy_path],
        columns=list(selection.columns),
    )
    if not existing.empty and run_name in set(existing["run_name"].astype(str)):
        if not overwrite:
            raise SystemExit(
                f"ERROR: run_name already exists in combined model-selection tables: {run_name}"
            )
        existing = existing[existing["run_name"].astype(str) != run_name]

    combined = pd.concat([existing, selection], ignore_index=True, sort=False)
    combined = clean_selection_table(combined, source="combined selection table")
    validate_selection_rows(combined, "combined model-selection table")
    combined.to_csv(all_runs_path, index=False)
    combined.to_csv(legacy_path, index=False)
    return {"selection_run": run_path, "selection_all": all_runs_path, "selection": legacy_path}


def clean_manifest_table(table: pd.DataFrame, source: str = "manifest table") -> pd.DataFrame:
    """Drop manifest rows without a run_name before saving combined manifests."""

    cleaned = table.copy()
    if "run_name" not in cleaned.columns:
        cleaned["run_name"] = np.nan
    text = cleaned["run_name"].astype(str).str.strip()
    cleaned.loc[text.eq("") | text.str.lower().isin({"nan", "none", "null"}), "run_name"] = np.nan
    before = len(cleaned)
    cleaned = cleaned.dropna(subset=["run_name"]).copy()
    dropped = before - len(cleaned)
    if dropped:
        logging.warning("Dropped %s malformed rows from %s", dropped, source)
    return cleaned


def write_manifest_tables(
    manifest: pd.DataFrame,
    results_dir: Path,
    run_name: str,
    overwrite: bool,
) -> dict[str, Path]:
    """Write run-specific manifest and update the legacy combined manifest."""

    results_dir.mkdir(parents=True, exist_ok=True)
    run_path = results_dir / f"factor_model_run_manifest_{run_name}.csv"
    legacy_path = results_dir / "factor_model_run_manifest.csv"
    manifest.to_csv(run_path, index=False)

    if legacy_path.exists():
        existing = pd.read_csv(legacy_path).reindex(columns=manifest.columns)
        existing = clean_manifest_table(existing, source=str(legacy_path))
    else:
        existing = pd.DataFrame(columns=manifest.columns)

    if not existing.empty and run_name in set(existing["run_name"].astype(str)):
        if not overwrite:
            raise SystemExit(f"ERROR: run_name already exists in {legacy_path}: {run_name}")
        existing = existing[existing["run_name"].astype(str) != run_name]

    combined = pd.concat([existing, manifest], ignore_index=True, sort=False)
    combined = clean_manifest_table(combined, source="combined manifest table")
    combined.to_csv(legacy_path, index=False)
    return {"manifest_run": run_path, "manifest": legacy_path}


def write_outputs(
    selection: pd.DataFrame,
    manifest: pd.DataFrame,
    scores: pd.DataFrame,
    loadings: pd.DataFrame,
    models: dict[tuple[str, int], FactorAnalysis | PCA],
    extra_info: dict[tuple[str, int], dict[str, Any]],
    final_scaler: dict[str, Any],
    roi_labels: pd.DataFrame,
    args: argparse.Namespace,
    run_name: str,
    out_dir: Path,
    results_dir: Path,
) -> dict[str, Path]:
    """Write tables and pickle files."""

    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    scores_path = out_dir / f"factor_scores_{run_name}.csv"
    loadings_path = out_dir / f"factor_loadings_{run_name}.csv"

    scores.to_csv(scores_path, index=False)
    loadings.to_csv(loadings_path, index=False)
    selection_paths = write_selection_tables(selection, results_dir, run_name, args.overwrite)
    manifest_paths = write_manifest_tables(manifest, results_dir, run_name, args.overwrite)

    for (model_type, k), model in models.items():
        joblib.dump(
            {
                "run_name": run_name,
                "model_type": model_type,
                "n_factors": k,
                "model": model,
                "roi_labels": roi_labels,
                "final_scaler": final_scaler,
                "extra_info": extra_info[(model_type, k)],
                "manifest": manifest,
            },
            model_dir / f"{run_name}_{model_type}_k{k}.pkl",
        )

    return {
        "scores": scores_path,
        "loadings": loadings_path,
        **selection_paths,
        **manifest_paths,
        "model_dir": model_dir,
    }


def plot_metric(
    selection: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
) -> None:
    """Write one model-selection diagnostic line plot."""

    plot_data = selection.dropna(subset=[metric]).copy()
    if plot_data.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model_type, group in plot_data.groupby("model_type", sort=False):
        group = group.sort_values("n_factors")
        ax.plot(group["n_factors"], group[metric], marker="o", label=model_type)
    ax.set_title(title)
    ax.set_xlabel("Number of factors/components")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=True)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def write_figures(selection: pd.DataFrame, figures_dir: Path, run_name: str) -> None:
    """Write simple diagnostic model-selection plots."""

    plot_metric(
        selection,
        "mean_test_reconstruction_mse",
        "Mean test reconstruction MSE",
        "FA/pPCA Model Selection: Reconstruction MSE",
        figures_dir / f"factor_model_selection_mse_{run_name}.png",
    )
    plot_metric(
        selection,
        "mean_test_reconstruction_r2",
        "Mean test reconstruction R2",
        "FA/pPCA Model Selection: Reconstruction R2",
        figures_dir / f"factor_model_selection_r2_{run_name}.png",
    )
    if selection["mean_test_log_likelihood"].notna().any():
        plot_metric(
            selection,
            "mean_test_log_likelihood",
            "Mean test log-likelihood",
            "FactorAnalysis Model Selection: Log-Likelihood",
            figures_dir / f"factor_model_selection_loglik_{run_name}.png",
        )


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    roi_matrix = resolve_path(args.roi_matrix)
    metadata_path = resolve_path(args.metadata)
    roi_labels_path = resolve_path(args.roi_labels)
    out_dir = resolve_path(args.out_dir)
    results_dir = resolve_path(args.results_dir)
    figures_dir = resolve_path(args.figures_dir)
    run_name = sanitize_run_name(args.run_name, args)
    model_types = model_types_to_fit(args.model_type)

    warnings_list: list[str] = []
    if args.standardization == "global":
        warning = (
            "Global standardization can leak information across CV folds and should "
            "only be used for exploratory plots, not final validation."
        )
        logging.warning(warning)
        warnings_list.append(warning)
    if args.standardization == "within_subject_run":
        warning = (
            "within_subject_run requested for final fitting; CV validation uses "
            "fold_zscore to avoid held-out group leakage."
        )
        logging.warning(warning)
        warnings_list.append(warning)
    if roi_matrix.name == "trialwise_roi_betas_schaefer100.csv":
        warnings_list.append("Input compatibility ROI matrix may already be standardized.")

    roi_df, metadata, roi_labels, roi_cols = load_inputs(roi_matrix, metadata_path, roi_labels_path)
    include_mask, filter_counts = apply_filters(metadata, args)
    if not include_mask.any():
        raise SystemExit("ERROR: all rows were removed by the selected filters.")

    X_all = roi_df.loc[:, roi_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)
    X_raw = X_all[include_mask.to_numpy(), :]
    metadata_used = metadata.loc[include_mask].reset_index(drop=True)
    n_factors = validate_n_factors(args.n_factors, X_raw.shape[0], X_raw.shape[1])

    ensure_outputs_can_be_written(
        run_name,
        out_dir,
        results_dir,
        figures_dir,
        model_types,
        n_factors,
        args.overwrite,
    )

    if args.dry_run:
        print(f"Run name: {run_name}")
        print(f"Model types: {model_types}")
        print(f"n_factors: {n_factors}")
        print(f"Rows used: {len(metadata_used)} / {len(metadata)}")
        print(f"ROI columns: {len(roi_cols)}")
        print(f"CV folds: {len(make_cv_splits(metadata_used, args.split_type))}")
        print(f"Standardization: {args.standardization}")
        return 0

    global_scaler = (
        fit_scaler_train_only(X_raw, method="zscore")
        if args.standardization == "global"
        else None
    )
    X_full, final_scaler = fit_final_standardization(
        X_raw,
        metadata_used,
        roi_cols,
        args.standardization,
    )
    selection, models, extra_info = fit_all_models(
        X_raw,
        X_full,
        metadata_used,
        roi_cols,
        model_types,
        n_factors,
        args,
        run_name,
        filter_counts,
        global_scaler,
    )
    manifest = make_manifest(
        args,
        run_name,
        roi_matrix,
        metadata_path,
        roi_labels_path,
        out_dir,
        results_dir,
        len(metadata),
        len(metadata_used),
        len(roi_cols),
        n_factors,
        model_types,
        warnings_list,
    )
    scores = make_factor_scores(X_full, metadata_used, models, max(n_factors))
    loadings = make_factor_loadings(roi_labels, models, max(n_factors))
    paths = write_outputs(
        selection,
        manifest,
        scores,
        loadings,
        models,
        extra_info,
        final_scaler,
        roi_labels,
        args,
        run_name,
        out_dir,
        results_dir,
    )
    write_figures(selection, figures_dir, run_name)

    print(f"Run name: {run_name}")
    print(f"Read ROI matrix {X_raw.shape} from {roi_matrix}")
    print(f"Fitted model types: {model_types}")
    print(f"Fitted n_factors: {n_factors}")
    print(f"Wrote run model selection to {paths['selection_run']}")
    print(f"Wrote combined model selection to {paths['selection_all']}")
    print(f"Wrote clean legacy model selection to {paths['selection']}")
    print(f"Wrote run manifest to {paths['manifest_run']}")
    print(f"Wrote combined manifest to {paths['manifest']}")
    print(f"Wrote factor scores to {paths['scores']}")
    print(f"Wrote factor loadings to {paths['loadings']}")
    print(f"Wrote model pickle files to {paths['model_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
