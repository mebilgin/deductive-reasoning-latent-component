#!/usr/bin/env python3
"""Validate FA/pPCA latent factor solutions.

The goal of this script is to complement reconstruction-based model selection
with stability, descriptive task/behavior structure, permutation controls, and
sensitivity-run loading comparisons. It intentionally avoids final mixed-effects
behavior models and unrelated latent analyses.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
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
DEFAULT_FACTOR_SCORES = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "latent_models"
    / "factor_scores_main_exclude_roi_outliers.csv"
)
DEFAULT_FACTOR_LOADINGS = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "latent_models"
    / "factor_loadings_main_exclude_roi_outliers.csv"
)
DEFAULT_MODEL_SELECTION = PROJECT_ROOT / "results" / "tables" / "factor_model_selection_all_runs.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIG_DIR = PROJECT_ROOT / "results" / "figures"
DEFAULT_CANDIDATE_K = (3, 4, 5, 6)
DEFAULT_SENSITIVITY_RUNS = (
    "sensitivity_correct_only",
    "sensitivity_exclude_low_behavior",
    "cross_task_generalization",
)

KEY_COLUMNS = ("subject", "task", "run", "beta_volume_index")
KEY_HELPERS = ("_subject_key", "_task_key", "_run_key", "_beta_key")
MODEL_TYPES = ("factor_analysis", "pca")
FACTOR_PREFIX = "factor_"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Validate candidate FA/pPCA factor solutions using stability, "
            "task/behavior summaries, permutation controls, and sensitivity runs."
        )
    )
    parser.add_argument("--roi-matrix", type=Path, default=DEFAULT_ROI_MATRIX)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--roi-labels", type=Path, default=DEFAULT_ROI_LABELS)
    parser.add_argument("--factor-scores", type=Path, default=DEFAULT_FACTOR_SCORES)
    parser.add_argument("--factor-loadings", type=Path, default=DEFAULT_FACTOR_LOADINGS)
    parser.add_argument("--model-selection", type=Path, default=DEFAULT_MODEL_SELECTION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--run-name", default="main_exclude_roi_outliers")
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Optional suffix appended to output filenames while preserving run_name inside tables.",
    )
    parser.add_argument("--candidate-k", type=int, nargs="+", default=list(DEFAULT_CANDIDATE_K))
    parser.add_argument("--model-type", choices=MODEL_TYPES, default="factor_analysis")
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument(
        "--n-split-half",
        type=int,
        default=50,
        help="Number of random balanced split-half iterations in addition to deterministic splits.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=0.01)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def warn(message: str, warnings: list[str]) -> None:
    """Log and collect a warning without failing the run."""

    logging.warning(message)
    warnings.append(message)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"ERROR: {label} not found: {path}")


def normalize_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add robust string keys used to align ROI, metadata, and score rows."""

    out = df.copy()
    for column in ("subject", "task"):
        if column not in out.columns:
            out[column] = ""
    out["_subject_key"] = out["subject"].astype(str).str.strip()
    out["_task_key"] = out["task"].astype(str).str.strip()

    if "run" not in out.columns:
        out["run"] = ""
    run_numeric = pd.to_numeric(out["run"], errors="coerce")
    run_string = out["run"].astype(str).str.replace(r"^run-", "", regex=True).str.strip()
    out["_run_key"] = np.where(
        run_numeric.notna(),
        run_numeric.astype("Int64").astype(str).str.zfill(2),
        run_string.str.zfill(2),
    )

    beta_source = "beta_volume_index" if "beta_volume_index" in out.columns else "trial_index"
    beta_numeric = pd.to_numeric(out.get(beta_source, pd.Series(np.nan, index=out.index)), errors="coerce")
    out["_beta_key"] = beta_numeric.astype("Int64").astype(str)
    return out


def factor_columns_for_k(k: int) -> list[str]:
    return [f"{FACTOR_PREFIX}{idx:02d}" for idx in range(1, k + 1)]


def filter_factor_table(
    table: pd.DataFrame,
    model_type: str,
    n_factors: int,
    run_name: str | None = None,
) -> pd.DataFrame:
    """Filter a scores/loadings table by model family, k, and optional run name."""

    subset = table.copy()
    if "model_type" in subset.columns:
        subset = subset[subset["model_type"].astype(str) == model_type]
    if "n_factors" in subset.columns:
        subset = subset[pd.to_numeric(subset["n_factors"], errors="coerce").eq(n_factors)]
    if run_name is not None and "run_name" in subset.columns:
        subset = subset[subset["run_name"].astype(str) == run_name]
    return subset.copy()


def load_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """Load all requested inputs and perform lightweight schema checks."""

    paths = {
        "roi_matrix": resolve_path(args.roi_matrix),
        "metadata": resolve_path(args.metadata),
        "roi_labels": resolve_path(args.roi_labels),
        "factor_scores": resolve_path(args.factor_scores),
        "factor_loadings": resolve_path(args.factor_loadings),
        "model_selection": resolve_path(args.model_selection),
    }
    for label, path in paths.items():
        require_file(path, label)

    roi_df = pd.read_csv(paths["roi_matrix"])
    metadata = pd.read_csv(paths["metadata"])
    roi_labels = pd.read_csv(paths["roi_labels"])
    factor_scores = pd.read_csv(paths["factor_scores"])
    factor_loadings = pd.read_csv(paths["factor_loadings"])
    model_selection = pd.read_csv(paths["model_selection"])
    roi_cols = get_roi_columns(roi_df)

    if len(roi_df) != len(metadata):
        raise SystemExit(
            f"ERROR: ROI matrix rows ({len(roi_df)}) do not match metadata rows ({len(metadata)})."
        )
    if len(roi_cols) != 100:
        logging.warning("Expected 100 ROI columns, found %s", len(roi_cols))
    return {
        "paths": paths,
        "roi_df": roi_df,
        "metadata": metadata,
        "roi_labels": roi_labels,
        "factor_scores": factor_scores,
        "factor_loadings": factor_loadings,
        "model_selection": model_selection,
        "roi_cols": roi_cols,
    }


def build_roi_dataset_for_solution(
    roi_df: pd.DataFrame,
    metadata: pd.DataFrame,
    factor_scores: pd.DataFrame,
    roi_cols: list[str],
    model_type: str,
    n_factors: int,
    run_name: str,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return ROI rows matching the filtered factor-score solution."""

    score_subset = filter_factor_table(factor_scores, model_type, n_factors, run_name)
    if score_subset.empty:
        raise ValueError(f"No factor-score rows found for {model_type} k={n_factors}.")

    score_subset = normalize_key_columns(score_subset)
    keys = score_subset.loc[:, list(KEY_HELPERS)].drop_duplicates().copy()
    keys["_score_order"] = np.arange(len(keys))

    roi_values = roi_df.loc[:, roi_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    base = pd.concat([metadata.reset_index(drop=True).copy(), roi_values], axis=1)
    base = normalize_key_columns(base)
    merged = keys.merge(base, on=list(KEY_HELPERS), how="left", sort=False)
    missing = merged[roi_cols].isna().all(axis=1)
    if missing.any():
        raise ValueError(
            f"Could not align {int(missing.sum())} factor-score rows to ROI rows for k={n_factors}."
        )
    merged = merged.sort_values("_score_order").reset_index(drop=True)
    X = merged.loc[:, roi_cols].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, merged


def load_loading_matrix(
    factor_loadings: pd.DataFrame,
    model_type: str,
    n_factors: int,
    run_name: str,
) -> np.ndarray:
    """Load an ROI x factor loading matrix from a long loading table."""

    subset = filter_factor_table(factor_loadings, model_type, n_factors, run_name)
    if subset.empty:
        raise ValueError(f"No factor-loadings rows found for {model_type} k={n_factors}.")
    factor_cols = factor_columns_for_k(n_factors)
    missing = [column for column in factor_cols if column not in subset.columns]
    if missing:
        raise ValueError(f"Loading table missing factor columns: {missing}")
    if "roi" in subset.columns:
        subset = subset.sort_values("roi")
    matrix = subset.loc[:, factor_cols].to_numpy(dtype=float)
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def output_run_name(run_name: str, suffix: str) -> str:
    """Return the run-name segment used in output filenames."""

    return f"{run_name}{suffix}" if suffix else run_name


def output_paths(args: argparse.Namespace, run_name: str) -> dict[str, Path]:
    out_dir = resolve_path(args.out_dir)
    fig_dir = resolve_path(args.fig_dir)
    file_run_name = output_run_name(run_name, args.output_suffix)
    global_suffix = args.output_suffix or ""
    return {
        "model_selection_summary": out_dir / f"model_selection_elbow_summary{global_suffix}.csv",
        "model_selection_r2_plot": fig_dir / f"model_selection_r2_by_k{global_suffix}.png",
        "model_selection_mse_plot": fig_dir / f"model_selection_mse_by_k{global_suffix}.png",
        "model_selection_loglik_plot": fig_dir / f"model_selection_loglik_by_k{global_suffix}.png",
        "split_half": out_dir / f"split_half_factor_stability_{file_run_name}.csv",
        "bootstrap": out_dir / f"bootstrap_factor_stability_{file_run_name}.csv",
        "stability_summary": out_dir / f"factor_stability_summary_{file_run_name}.csv",
        "task_summary": out_dir / f"task_general_specific_summary_{file_run_name}.csv",
        "permutation": out_dir / f"permutation_tests_{file_run_name}.csv",
        "stability_plot": fig_dir / f"stability_by_k_{file_run_name}.png",
        "task_effect_plot": fig_dir / f"task_effect_by_factor_{file_run_name}.png",
        "rt_corr_plot": fig_dir / f"rt_correlation_by_factor_{file_run_name}.png",
        "permutation_task_plot": fig_dir / f"permutation_task_effects_{file_run_name}.png",
        "sensitivity_similarity": out_dir / f"sensitivity_loading_similarity{global_suffix}.csv",
    }


def ensure_can_write(paths: dict[str, Path], overwrite: bool) -> None:
    """Prevent accidental overwrites unless requested."""

    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        text = "\n".join(str(path) for path in existing)
        raise SystemExit("ERROR: validation outputs already exist. Pass --overwrite.\n" + text)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)


def create_model_selection_summary(
    selection: pd.DataFrame,
    candidate_k: list[int],
    out_path: Path,
) -> pd.DataFrame:
    """Create an elbow-style summary with deltas from the previous k."""

    required = [
        "run_name",
        "model_type",
        "n_factors",
        "mean_test_reconstruction_mse",
        "mean_test_reconstruction_r2",
    ]
    missing = [column for column in required if column not in selection.columns]
    if missing:
        raise SystemExit(f"ERROR: model-selection table missing columns: {missing}")

    keep_cols = required.copy()
    if "mean_test_log_likelihood" in selection.columns:
        keep_cols.append("mean_test_log_likelihood")
    summary = selection.loc[:, keep_cols].copy()
    summary["n_factors"] = pd.to_numeric(summary["n_factors"], errors="coerce")
    summary = summary.dropna(subset=["run_name", "model_type", "n_factors"]).copy()
    summary["n_factors"] = summary["n_factors"].astype(int)
    summary = summary.sort_values(["run_name", "model_type", "n_factors"]).reset_index(drop=True)
    summary["delta_r2_from_previous_k"] = summary.groupby(["run_name", "model_type"])[
        "mean_test_reconstruction_r2"
    ].diff()
    summary["delta_mse_from_previous_k"] = summary.groupby(["run_name", "model_type"])[
        "mean_test_reconstruction_mse"
    ].diff()
    summary["is_candidate_k"] = summary["n_factors"].isin(candidate_k)
    summary.to_csv(out_path, index=False)
    return summary


def plot_model_selection(summary: pd.DataFrame, metric: str, ylabel: str, path: Path) -> None:
    """Plot model-selection metric by k for all available runs."""

    if metric not in summary.columns:
        return
    plot_data = summary.dropna(subset=[metric]).copy()
    if plot_data.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for (run_name, model_type), group in plot_data.groupby(["run_name", "model_type"], sort=False):
        group = group.sort_values("n_factors")
        ax.plot(
            group["n_factors"],
            group[metric],
            marker="o",
            linewidth=1.5,
            label=f"{run_name} / {model_type}",
        )
    ax.set_xlabel("Number of factors/components")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, frameon=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def fit_loading_model(
    X: np.ndarray,
    model_type: str,
    n_factors: int,
    random_state: int,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """Fit FA/PCA to standardized ROI data and return ROI x factor loadings."""

    if X.shape[0] <= n_factors:
        raise ValueError(f"Not enough rows ({X.shape[0]}) to fit k={n_factors}.")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    if model_type == "factor_analysis":
        model = FactorAnalysis(
            n_components=n_factors,
            random_state=random_state,
            max_iter=max_iter,
            tol=tol,
            svd_method="randomized",
        )
    elif model_type == "pca":
        model = PCA(n_components=n_factors, svd_solver="full", random_state=random_state)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    model.fit(X_scaled)
    return np.nan_to_num(model.components_.T, nan=0.0, posinf=0.0, neginf=0.0)


def column_correlation_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Column-wise correlation matrix between two loading matrices."""

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a_centered = a - np.nanmean(a, axis=0, keepdims=True)
    b_centered = b - np.nanmean(b, axis=0, keepdims=True)
    a_norm = np.sqrt(np.nansum(a_centered**2, axis=0))
    b_norm = np.sqrt(np.nansum(b_centered**2, axis=0))
    denom = np.outer(a_norm, b_norm)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = a_centered.T @ b_centered / denom
    return corr


def congruence_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tucker factor congruence coefficient matrix."""

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.outer(np.sqrt(np.nansum(a**2, axis=0)), np.sqrt(np.nansum(b**2, axis=0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        congruence = a.T @ b / denom
    return congruence


def matched_abs_values(matrix: np.ndarray) -> np.ndarray:
    """Return optimal absolute matched values from a factor similarity matrix."""

    matrix = np.asarray(matrix, dtype=float)
    if matrix.size == 0:
        return np.array([], dtype=float)
    score = np.nan_to_num(np.abs(matrix), nan=-1.0, posinf=-1.0, neginf=-1.0)
    rows, cols = linear_sum_assignment(-score)
    return np.abs(matrix[rows, cols])


def loading_similarity_metrics(reference: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Compare loading matrices before and after Procrustes alignment."""

    before = matched_abs_values(column_correlation_matrix(reference, target))
    rotation, _ = orthogonal_procrustes(target, reference)
    aligned = target @ rotation
    after_corr = matched_abs_values(column_correlation_matrix(reference, aligned))
    after_congruence = matched_abs_values(congruence_matrix(reference, aligned))
    return {
        "mean_loading_corr_before_alignment": mean_or_nan(before),
        "mean_loading_corr_after_procrustes": mean_or_nan(after_corr),
        "min_loading_corr_after_procrustes": min_or_nan(after_corr),
        "mean_factor_congruence": mean_or_nan(after_congruence),
        "min_factor_congruence": min_or_nan(after_congruence),
    }


def mean_or_nan(values: np.ndarray | list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else np.nan


def sd_or_nan(values: np.ndarray | list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=0)) if arr.size else np.nan


def min_or_nan(values: np.ndarray | list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.min(arr)) if arr.size else np.nan


def make_run_group_labels(metadata: pd.DataFrame) -> pd.Series:
    meta = normalize_key_columns(metadata)
    return meta["_subject_key"] + "|" + meta["_task_key"] + "|" + meta["_run_key"]


def split_indices_by_run_groups(
    metadata: pd.DataFrame,
    n_random: int,
    rng: np.random.Generator,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Create deterministic and random split-half partitions over run groups."""

    meta = normalize_key_columns(metadata)
    group_labels = make_run_group_labels(meta)
    groups = np.array(sorted(group_labels.unique()))
    group_to_indices = {
        group: np.where(group_labels.to_numpy() == group)[0] for group in groups
    }
    splits: list[tuple[str, np.ndarray, np.ndarray]] = []

    if len(groups) >= 2:
        half_a = groups[::2]
        half_b = groups[1::2]
        splits.append(
            (
                "odd_even_sorted",
                np.concatenate([group_to_indices[group] for group in half_a]),
                np.concatenate([group_to_indices[group] for group in half_b]),
            )
        )

    run_numeric = pd.to_numeric(meta["_run_key"], errors="coerce")
    first_groups: list[str] = []
    second_groups: list[str] = []
    for _, group in meta.assign(_run_numeric=run_numeric, _group=group_labels).groupby(
        ["_subject_key", "_task_key"],
        sort=True,
    ):
        unique_runs = group[["_run_numeric", "_group"]].drop_duplicates().sort_values("_run_numeric")
        if len(unique_runs) >= 2:
            first_groups.append(str(unique_runs.iloc[0]["_group"]))
            second_groups.append(str(unique_runs.iloc[1]["_group"]))
    if first_groups and second_groups:
        splits.append(
            (
                "first_run_vs_second_run",
                np.concatenate([group_to_indices[group] for group in first_groups if group in group_to_indices]),
                np.concatenate([group_to_indices[group] for group in second_groups if group in group_to_indices]),
            )
        )

    for split_id in range(1, max(0, n_random) + 1):
        shuffled = groups.copy()
        rng.shuffle(shuffled)
        cut = len(shuffled) // 2
        if cut == 0 or cut == len(shuffled):
            continue
        half_a = shuffled[:cut]
        half_b = shuffled[cut:]
        splits.append(
            (
                f"random_balanced_{split_id:03d}",
                np.concatenate([group_to_indices[group] for group in half_a]),
                np.concatenate([group_to_indices[group] for group in half_b]),
            )
        )
    return splits


def run_split_half_stability(
    X: np.ndarray,
    metadata: pd.DataFrame,
    model_type: str,
    candidate_k: list[int],
    run_name: str,
    args: argparse.Namespace,
    warnings: list[str],
) -> pd.DataFrame:
    """Fit models on split halves and compare loading stability."""

    rng = np.random.default_rng(args.random_state)
    splits = split_indices_by_run_groups(metadata, args.n_split_half, rng)
    rows: list[dict[str, Any]] = []
    if not splits:
        warn("No valid run-group split-half partitions were available.", warnings)
        return pd.DataFrame(rows)

    for k in candidate_k:
        for split_number, (split_id, idx_a, idx_b) in enumerate(splits, start=1):
            try:
                loading_a = fit_loading_model(
                    X[idx_a],
                    model_type,
                    k,
                    args.random_state + 1000 * k + split_number,
                    args.max_iter,
                    args.tol,
                )
                loading_b = fit_loading_model(
                    X[idx_b],
                    model_type,
                    k,
                    args.random_state + 2000 * k + split_number,
                    args.max_iter,
                    args.tol,
                )
                metrics = loading_similarity_metrics(loading_a, loading_b)
                rows.append(
                    {
                        "run_name": run_name,
                        "model_type": model_type,
                        "n_factors": k,
                        "split_id": split_id,
                        "n_trials_half_a": len(idx_a),
                        "n_trials_half_b": len(idx_b),
                        **metrics,
                    }
                )
            except Exception as exc:
                warn(f"Split-half failed for k={k}, split={split_id}: {exc}", warnings)
    return pd.DataFrame(rows)


def run_bootstrap_stability(
    X: np.ndarray,
    metadata: pd.DataFrame,
    reference_loadings: dict[int, np.ndarray],
    model_type: str,
    candidate_k: list[int],
    run_name: str,
    args: argparse.Namespace,
    warnings: list[str],
) -> pd.DataFrame:
    """Bootstrap subjects and compare loadings to the reference solution."""

    rng = np.random.default_rng(args.random_state + 10_000)
    meta = normalize_key_columns(metadata)
    subjects = np.array(sorted(meta["_subject_key"].unique()))
    subject_to_indices = {
        subject: np.where(meta["_subject_key"].to_numpy() == subject)[0] for subject in subjects
    }
    rows: list[dict[str, Any]] = []
    if len(subjects) < 2:
        warn("Fewer than two subjects available for bootstrap stability.", warnings)
        return pd.DataFrame(rows)

    for k in candidate_k:
        if k not in reference_loadings:
            warn(f"Skipping bootstrap k={k}; reference loadings unavailable.", warnings)
            continue
        reference = reference_loadings[k]
        for bootstrap_id in range(1, max(0, args.n_bootstrap) + 1):
            try:
                sampled = rng.choice(subjects, size=len(subjects), replace=True)
                indices = np.concatenate([subject_to_indices[subject] for subject in sampled])
                boot_loading = fit_loading_model(
                    X[indices],
                    model_type,
                    k,
                    args.random_state + 30_000 + 1000 * k + bootstrap_id,
                    args.max_iter,
                    args.tol,
                )
                metrics = loading_similarity_metrics(reference, boot_loading)
                rows.append(
                    {
                        "run_name": run_name,
                        "model_type": model_type,
                        "n_factors": k,
                        "bootstrap_id": bootstrap_id,
                        "n_subjects_sampled": len(sampled),
                        "mean_loading_corr_after_procrustes": metrics[
                            "mean_loading_corr_after_procrustes"
                        ],
                        "min_loading_corr_after_procrustes": metrics[
                            "min_loading_corr_after_procrustes"
                        ],
                        "mean_factor_congruence": metrics["mean_factor_congruence"],
                        "min_factor_congruence": metrics["min_factor_congruence"],
                    }
                )
            except Exception as exc:
                warn(f"Bootstrap failed for k={k}, bootstrap={bootstrap_id}: {exc}", warnings)
    return pd.DataFrame(rows)


def create_stability_summary(
    split_half: pd.DataFrame,
    bootstrap: pd.DataFrame,
    candidate_k: list[int],
    run_name: str,
    model_type: str,
) -> pd.DataFrame:
    """Aggregate split-half and bootstrap stability by k."""

    rows: list[dict[str, Any]] = []
    for k in candidate_k:
        split_vals = (
            split_half.loc[split_half["n_factors"].eq(k), "mean_factor_congruence"].to_numpy(dtype=float)
            if not split_half.empty
            else np.array([], dtype=float)
        )
        boot_vals = (
            bootstrap.loc[bootstrap["n_factors"].eq(k), "mean_factor_congruence"].to_numpy(dtype=float)
            if not bootstrap.empty
            else np.array([], dtype=float)
        )
        mean_split = mean_or_nan(split_vals)
        mean_boot = mean_or_nan(boot_vals)
        if np.isfinite(mean_split) and np.isfinite(mean_boot) and mean_split >= 0.85 and mean_boot >= 0.85:
            flag = "stable"
        elif np.isfinite(mean_split) and np.isfinite(mean_boot) and mean_split >= 0.75 and mean_boot >= 0.75:
            flag = "moderate"
        else:
            flag = "unstable"
        rows.append(
            {
                "run_name": run_name,
                "model_type": model_type,
                "n_factors": k,
                "mean_split_half_congruence": mean_split,
                "sd_split_half_congruence": sd_or_nan(split_vals),
                "min_split_half_congruence": min_or_nan(split_vals),
                "mean_bootstrap_congruence": mean_boot,
                "sd_bootstrap_congruence": sd_or_nan(boot_vals),
                "min_bootstrap_congruence": min_or_nan(boot_vals),
                "suggested_stability_flag": flag,
            }
        )
    return pd.DataFrame(rows)


def parse_bool_series(series: pd.Series) -> pd.Series:
    """Parse heterogeneous booleans from CSVs."""

    if series.dtype == bool:
        return series
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "t"})


def cohen_d(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> float:
    """Cohen's d using pooled SD; returns NaN for degenerate groups."""

    a_arr = pd.to_numeric(pd.Series(a), errors="coerce").dropna().to_numpy(dtype=float)
    b_arr = pd.to_numeric(pd.Series(b), errors="coerce").dropna().to_numpy(dtype=float)
    if len(a_arr) < 2 or len(b_arr) < 2:
        return np.nan
    pooled = np.sqrt(((len(a_arr) - 1) * np.var(a_arr, ddof=1) + (len(b_arr) - 1) * np.var(b_arr, ddof=1)) / (len(a_arr) + len(b_arr) - 2))
    if pooled <= 1e-12:
        return np.nan
    return float((np.mean(a_arr) - np.mean(b_arr)) / pooled)


def safe_ttest(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> tuple[float, float]:
    a_arr = pd.to_numeric(pd.Series(a), errors="coerce").dropna().to_numpy(dtype=float)
    b_arr = pd.to_numeric(pd.Series(b), errors="coerce").dropna().to_numpy(dtype=float)
    if len(a_arr) < 2 or len(b_arr) < 2:
        return np.nan, np.nan
    result = stats.ttest_ind(a_arr, b_arr, equal_var=False, nan_policy="omit")
    return float(result.statistic), float(result.pvalue)


def safe_pearson(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> tuple[float, float]:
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


def enrich_scores_with_qc(scores: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Add QC flags from metadata to score rows when absent."""

    scores_keyed = normalize_key_columns(scores)
    metadata_keyed = normalize_key_columns(metadata)
    qc_cols = [
        "has_missing_rt",
        "usable_behavior_rt",
        "accuracy_numeric",
        "response_time_numeric",
        "incorrect_or_missing",
    ]
    available = [column for column in qc_cols if column in metadata_keyed.columns and column not in scores_keyed.columns]
    if not available:
        return scores_keyed
    qc = metadata_keyed.loc[:, list(KEY_HELPERS) + available].drop_duplicates(list(KEY_HELPERS))
    return scores_keyed.merge(qc, on=list(KEY_HELPERS), how="left")


def behavior_associated_in_both_tasks(frame: pd.DataFrame, factor_col: str) -> bool:
    """Heuristic for the requested descriptive task-general label."""

    task_flags: list[bool] = []
    for _, group in frame.groupby(frame["task"].astype(str).str.lower(), sort=False):
        rt_mask = pd.Series(True, index=group.index)
        if "usable_behavior_rt" in group.columns:
            rt_mask = parse_bool_series(group["usable_behavior_rt"])
        rt_r, _ = safe_pearson(group.loc[rt_mask, factor_col], group.loc[rt_mask, "response_time"])
        acc_r, _ = safe_pearson(group[factor_col], group["accuracy"])
        task_flags.append(
            (np.isfinite(rt_r) and abs(rt_r) >= 0.10)
            or (np.isfinite(acc_r) and abs(acc_r) >= 0.10)
        )
    return len(task_flags) >= 2 and all(task_flags[:2])


def create_task_general_specific_summary(
    factor_scores: pd.DataFrame,
    metadata: pd.DataFrame,
    candidate_k: list[int],
    model_type: str,
    run_name: str,
    warnings: list[str],
) -> pd.DataFrame:
    """Summarize descriptive task, condition, RT, and accuracy associations."""

    rows: list[dict[str, Any]] = []
    for k in candidate_k:
        subset = filter_factor_table(factor_scores, model_type, k, run_name)
        if subset.empty:
            warn(f"Skipping task summary for k={k}; factor scores unavailable.", warnings)
            continue
        subset = enrich_scores_with_qc(subset, metadata)
        subset["task_norm"] = subset["task"].astype(str).str.lower()
        subset["load_num"] = pd.to_numeric(subset.get("load", np.nan), errors="coerce")
        subset["accuracy"] = pd.to_numeric(subset.get("accuracy", np.nan), errors="coerce")
        subset["response_time"] = pd.to_numeric(subset.get("response_time", np.nan), errors="coerce")
        subset["valid_bool"] = parse_bool_series(subset.get("validity", pd.Series(False, index=subset.index)))
        subset["polarity_norm"] = subset.get("polarity", pd.Series("", index=subset.index)).astype(str).str.lower()
        if "has_missing_rt" in subset.columns:
            subset["has_missing_rt_numeric"] = parse_bool_series(subset["has_missing_rt"]).astype(float)
        else:
            subset["has_missing_rt_numeric"] = subset["response_time"].isna().astype(float)

        syllogisms = subset["task_norm"].str.contains("syllog", na=False)
        transitive = subset["task_norm"].str.contains("trans", na=False)
        load_2 = subset["load_num"].eq(2)
        load_3 = subset["load_num"].eq(3)
        valid_true = subset["valid_bool"]
        valid_false = ~subset["valid_bool"]
        affirm = subset["polarity_norm"].str.contains("affirm", na=False)
        negate = subset["polarity_norm"].str.contains("negate", na=False)
        rt_mask = subset["response_time"].notna()
        if "usable_behavior_rt" in subset.columns:
            rt_mask &= parse_bool_series(subset["usable_behavior_rt"])

        for idx, factor_col in enumerate(factor_columns_for_k(k), start=1):
            if factor_col not in subset.columns:
                warn(f"Skipping missing score column {factor_col} for k={k}.", warnings)
                continue
            task_t, task_p = safe_ttest(subset.loc[syllogisms, factor_col], subset.loc[transitive, factor_col])
            corr_rt, p_rt = safe_pearson(subset.loc[rt_mask, factor_col], subset.loc[rt_mask, "response_time"])
            corr_accuracy, p_accuracy = safe_pearson(subset[factor_col], subset["accuracy"])
            corr_missing_rt, p_missing_rt = safe_pearson(
                subset[factor_col],
                subset["has_missing_rt_numeric"],
            )
            d_task = cohen_d(subset.loc[syllogisms, factor_col], subset.loc[transitive, factor_col])
            if np.isfinite(d_task) and abs(d_task) >= 0.50:
                interpretation = "candidate_task_specific"
            elif np.isfinite(d_task) and abs(d_task) < 0.20 and behavior_associated_in_both_tasks(subset, factor_col):
                interpretation = "candidate_task_general"
            else:
                interpretation = "unclear"

            rows.append(
                {
                    "run_name": run_name,
                    "model_type": model_type,
                    "n_factors": k,
                    "factor": f"factor_{idx:02d}",
                    "mean_syllogisms": mean_or_nan(subset.loc[syllogisms, factor_col]),
                    "mean_transitive": mean_or_nan(subset.loc[transitive, factor_col]),
                    "cohen_d_task": d_task,
                    "task_t": task_t,
                    "task_p": task_p,
                    "mean_load_2": mean_or_nan(subset.loc[load_2, factor_col]),
                    "mean_load_3": mean_or_nan(subset.loc[load_3, factor_col]),
                    "cohen_d_load": cohen_d(subset.loc[load_3, factor_col], subset.loc[load_2, factor_col]),
                    "mean_valid_true": mean_or_nan(subset.loc[valid_true, factor_col]),
                    "mean_valid_false": mean_or_nan(subset.loc[valid_false, factor_col]),
                    "cohen_d_validity": cohen_d(
                        subset.loc[valid_true, factor_col],
                        subset.loc[valid_false, factor_col],
                    ),
                    "mean_affirm": mean_or_nan(subset.loc[affirm, factor_col]),
                    "mean_negate": mean_or_nan(subset.loc[negate, factor_col]),
                    "cohen_d_polarity": cohen_d(subset.loc[affirm, factor_col], subset.loc[negate, factor_col]),
                    "corr_rt": corr_rt,
                    "p_rt": p_rt,
                    "corr_accuracy": corr_accuracy,
                    "p_accuracy": p_accuracy,
                    "corr_missing_rt": corr_missing_rt,
                    "p_missing_rt": p_missing_rt,
                    "provisional_interpretation": interpretation,
                }
            )
    return pd.DataFrame(rows)


def cohen_d_vector(scores: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Vectorized Cohen's d for score columns."""

    a = scores[mask_a, :]
    b = scores[mask_b, :]
    if a.shape[0] < 2 or b.shape[0] < 2:
        return np.full(scores.shape[1], np.nan)
    mean_a = np.nanmean(a, axis=0)
    mean_b = np.nanmean(b, axis=0)
    var_a = np.nanvar(a, axis=0, ddof=1)
    var_b = np.nanvar(b, axis=0, ddof=1)
    pooled = np.sqrt(((a.shape[0] - 1) * var_a + (b.shape[0] - 1) * var_b) / (a.shape[0] + b.shape[0] - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        effect = (mean_a - mean_b) / pooled
    return effect


def effect_masks(frame: pd.DataFrame, effect_type: str, labels: pd.Series | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return contrast masks for a requested effect."""

    if labels is None:
        if effect_type == "task":
            labels = frame["task"]
        elif effect_type == "load":
            labels = frame["load"]
        elif effect_type == "validity":
            labels = frame["validity"]
        elif effect_type == "polarity":
            labels = frame["polarity"]
        else:
            raise ValueError(f"Unsupported effect_type: {effect_type}")

    if effect_type == "task":
        text = labels.astype(str).str.lower()
        return text.str.contains("syllog", na=False).to_numpy(), text.str.contains("trans", na=False).to_numpy()
    if effect_type == "load":
        numeric = pd.to_numeric(labels, errors="coerce")
        return numeric.eq(3).to_numpy(), numeric.eq(2).to_numpy()
    if effect_type == "validity":
        parsed = parse_bool_series(labels)
        return parsed.to_numpy(), (~parsed).to_numpy()
    if effect_type == "polarity":
        text = labels.astype(str).str.lower()
        return text.str.contains("affirm", na=False).to_numpy(), text.str.contains("negate", na=False).to_numpy()
    raise ValueError(f"Unsupported effect_type: {effect_type}")


def permute_labels_within_groups(
    labels: pd.Series,
    frame: pd.DataFrame,
    group_cols: list[str],
    rng: np.random.Generator,
) -> pd.Series:
    """Shuffle labels within requested grouping columns when possible."""

    out = labels.reset_index(drop=True).copy()
    groups = frame.reset_index(drop=True).groupby(group_cols, dropna=False, sort=False).indices
    for indices in groups.values():
        idx = np.asarray(indices, dtype=int)
        values = out.iloc[idx].to_numpy(copy=True)
        if len(np.unique(values.astype(str))) > 1:
            out.iloc[idx] = rng.permutation(values)
    return out


def run_permutation_tests(
    factor_scores: pd.DataFrame,
    metadata: pd.DataFrame,
    candidate_k: list[int],
    model_type: str,
    run_name: str,
    n_permutations: int,
    random_state: int,
    warnings: list[str],
) -> pd.DataFrame:
    """Permutation controls for task and condition score associations."""

    rng = np.random.default_rng(random_state + 20_000)
    rows: list[dict[str, Any]] = []
    effect_specs = {
        "task": ("task", ["subject"]),
        "load": ("load", ["subject", "task"]),
        "validity": ("validity", ["subject", "task"]),
        "polarity": ("polarity", ["subject", "task"]),
    }

    for k in candidate_k:
        subset = filter_factor_table(factor_scores, model_type, k, run_name)
        if subset.empty:
            warn(f"Skipping permutation tests for k={k}; factor scores unavailable.", warnings)
            continue
        subset = enrich_scores_with_qc(subset, metadata).reset_index(drop=True)
        factor_cols = [column for column in factor_columns_for_k(k) if column in subset.columns]
        if len(factor_cols) != k:
            warn(f"Skipping permutation tests for k={k}; expected {k} factor columns, found {len(factor_cols)}.", warnings)
            continue
        scores = subset.loc[:, factor_cols].to_numpy(dtype=float)

        for effect_type, (label_col, group_cols) in effect_specs.items():
            if label_col not in subset.columns:
                warn(f"Skipping {effect_type} permutations for k={k}; column {label_col} unavailable.", warnings)
                continue
            mask_a, mask_b = effect_masks(subset, effect_type)
            observed = np.abs(cohen_d_vector(scores, mask_a, mask_b))
            null = np.full((max(0, n_permutations), k), np.nan)
            available_group_cols = [column for column in group_cols if column in subset.columns]
            if not available_group_cols:
                available_group_cols = ["_subject_key"] if "_subject_key" in subset.columns else []

            for perm_id in range(max(0, n_permutations)):
                if available_group_cols:
                    shuffled = permute_labels_within_groups(
                        subset[label_col],
                        subset,
                        available_group_cols,
                        rng,
                    )
                else:
                    shuffled = pd.Series(rng.permutation(subset[label_col].to_numpy()), index=subset.index)
                perm_a, perm_b = effect_masks(subset, effect_type, shuffled)
                null[perm_id, :] = np.abs(cohen_d_vector(scores, perm_a, perm_b))

            for idx, factor_col in enumerate(factor_cols):
                null_values = null[:, idx]
                finite_null = null_values[np.isfinite(null_values)]
                obs = observed[idx]
                empirical_p = (
                    float((np.sum(finite_null >= obs) + 1) / (len(finite_null) + 1))
                    if np.isfinite(obs) and len(finite_null)
                    else np.nan
                )
                rows.append(
                    {
                        "run_name": run_name,
                        "model_type": model_type,
                        "n_factors": k,
                        "factor": factor_col,
                        "effect_type": effect_type,
                        "observed_abs_effect": obs,
                        "permutation_mean": mean_or_nan(finite_null),
                        "permutation_sd": sd_or_nan(finite_null),
                        "empirical_p": empirical_p,
                        "n_permutations": len(finite_null),
                    }
                )
    return pd.DataFrame(rows)


def plot_stability(summary: pd.DataFrame, path: Path) -> None:
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    summary = summary.sort_values("n_factors")
    ax.plot(summary["n_factors"], summary["mean_split_half_congruence"], marker="o", label="Split-half")
    ax.plot(summary["n_factors"], summary["mean_bootstrap_congruence"], marker="o", label="Bootstrap")
    ax.axhline(0.85, color="0.35", linestyle="--", linewidth=1, label="Stable threshold")
    ax.axhline(0.75, color="0.55", linestyle=":", linewidth=1, label="Moderate threshold")
    ax.set_xlabel("Number of factors")
    ax.set_ylabel("Mean factor congruence")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_bar_by_factor(summary: pd.DataFrame, value_col: str, ylabel: str, path: Path) -> None:
    if summary.empty or value_col not in summary.columns:
        return
    data = summary.dropna(subset=[value_col]).copy()
    if data.empty:
        return
    data["label"] = "k" + data["n_factors"].astype(str) + "_" + data["factor"].astype(str).str.replace("factor_", "f")
    fig, ax = plt.subplots(figsize=(max(8, len(data) * 0.35), 4.5))
    ax.bar(np.arange(len(data)), data[value_col])
    ax.axhline(0, color="0.2", linewidth=0.8)
    ax.set_xticks(np.arange(len(data)))
    ax.set_xticklabels(data["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_permutation_task_effects(permutation: pd.DataFrame, path: Path) -> None:
    if permutation.empty:
        return
    data = permutation[permutation["effect_type"].eq("task")].copy()
    if data.empty:
        return
    data["label"] = "k" + data["n_factors"].astype(str) + "_" + data["factor"].astype(str).str.replace("factor_", "f")
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(max(8, len(data) * 0.4), 4.5))
    ax.scatter(x, data["observed_abs_effect"], label="Observed |d|", zorder=3)
    ax.errorbar(
        x,
        data["permutation_mean"],
        yerr=data["permutation_sd"],
        fmt="o",
        color="0.4",
        label="Permutation mean +/- SD",
        zorder=2,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(data["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Task effect |Cohen's d|")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def compare_sensitivity_loadings(
    main_loadings: pd.DataFrame,
    main_loading_path: Path,
    model_type: str,
    candidate_k: list[int],
    run_name: str,
    warnings: list[str],
) -> pd.DataFrame:
    """Compare main-run loadings against available sensitivity-run loadings."""

    rows: list[dict[str, Any]] = []
    loadings_dir = main_loading_path.parent
    for sensitivity_run in DEFAULT_SENSITIVITY_RUNS:
        sensitivity_path = loadings_dir / f"factor_loadings_{sensitivity_run}.csv"
        if not sensitivity_path.exists():
            warn(f"Sensitivity loading file missing; skipping: {sensitivity_path}", warnings)
            continue
        sensitivity = pd.read_csv(sensitivity_path)
        for k in candidate_k:
            try:
                main_matrix = load_loading_matrix(main_loadings, model_type, k, run_name)
                sensitivity_matrix = load_loading_matrix(sensitivity, model_type, k, sensitivity_run)
                metrics = loading_similarity_metrics(main_matrix, sensitivity_matrix)
                rows.append(
                    {
                        "main_run_name": run_name,
                        "sensitivity_run_name": sensitivity_run,
                        "model_type": model_type,
                        "n_factors": k,
                        "mean_loading_corr_after_procrustes": metrics[
                            "mean_loading_corr_after_procrustes"
                        ],
                        "min_loading_corr_after_procrustes": metrics[
                            "min_loading_corr_after_procrustes"
                        ],
                        "mean_factor_congruence": metrics["mean_factor_congruence"],
                        "min_factor_congruence": metrics["min_factor_congruence"],
                    }
                )
            except Exception as exc:
                warn(f"Sensitivity comparison failed for {sensitivity_run} k={k}: {exc}", warnings)
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    candidate_k = sorted(set(int(k) for k in args.candidate_k))
    if any(k < 1 for k in candidate_k):
        raise SystemExit(f"ERROR: candidate-k values must be >= 1: {candidate_k}")
    warnings: list[str] = []

    inputs = load_inputs(args)
    paths = output_paths(args, args.run_name)
    ensure_can_write(paths, args.overwrite)

    model_selection_summary = create_model_selection_summary(
        inputs["model_selection"],
        candidate_k,
        paths["model_selection_summary"],
    )
    plot_model_selection(
        model_selection_summary,
        "mean_test_reconstruction_r2",
        "Mean test reconstruction R2",
        paths["model_selection_r2_plot"],
    )
    plot_model_selection(
        model_selection_summary,
        "mean_test_reconstruction_mse",
        "Mean test reconstruction MSE",
        paths["model_selection_mse_plot"],
    )
    if "mean_test_log_likelihood" in model_selection_summary.columns:
        plot_model_selection(
            model_selection_summary,
            "mean_test_log_likelihood",
            "Mean test log-likelihood",
            paths["model_selection_loglik_plot"],
        )

    reference_loadings: dict[int, np.ndarray] = {}
    X_by_k: dict[int, np.ndarray] = {}
    meta_by_k: dict[int, pd.DataFrame] = {}
    available_k: list[int] = []
    for k in candidate_k:
        try:
            reference_loadings[k] = load_loading_matrix(
                inputs["factor_loadings"],
                args.model_type,
                k,
                args.run_name,
            )
            X_k, meta_k = build_roi_dataset_for_solution(
                inputs["roi_df"],
                inputs["metadata"],
                inputs["factor_scores"],
                inputs["roi_cols"],
                args.model_type,
                k,
                args.run_name,
            )
            X_by_k[k] = X_k
            meta_by_k[k] = meta_k
            available_k.append(k)
        except Exception as exc:
            warn(f"Skipping candidate k={k}: {exc}", warnings)

    if not available_k:
        raise SystemExit("ERROR: none of the requested candidate k values were available.")

    split_frames: list[pd.DataFrame] = []
    boot_frames: list[pd.DataFrame] = []
    for k in available_k:
        split_frames.append(
            run_split_half_stability(
                X_by_k[k],
                meta_by_k[k],
                args.model_type,
                [k],
                args.run_name,
                args,
                warnings,
            )
        )
        boot_frames.append(
            run_bootstrap_stability(
                X_by_k[k],
                meta_by_k[k],
                reference_loadings,
                args.model_type,
                [k],
                args.run_name,
                args,
                warnings,
            )
        )

    split_half = pd.concat(split_frames, ignore_index=True) if split_frames else pd.DataFrame()
    bootstrap = pd.concat(boot_frames, ignore_index=True) if boot_frames else pd.DataFrame()
    split_half.to_csv(paths["split_half"], index=False)
    bootstrap.to_csv(paths["bootstrap"], index=False)

    stability_summary = create_stability_summary(
        split_half,
        bootstrap,
        available_k,
        args.run_name,
        args.model_type,
    )
    stability_summary.to_csv(paths["stability_summary"], index=False)

    task_summary = create_task_general_specific_summary(
        inputs["factor_scores"],
        inputs["metadata"],
        available_k,
        args.model_type,
        args.run_name,
        warnings,
    )
    task_summary.to_csv(paths["task_summary"], index=False)

    permutation = run_permutation_tests(
        inputs["factor_scores"],
        inputs["metadata"],
        available_k,
        args.model_type,
        args.run_name,
        args.n_permutations,
        args.random_state,
        warnings,
    )
    permutation.to_csv(paths["permutation"], index=False)

    sensitivity = compare_sensitivity_loadings(
        inputs["factor_loadings"],
        inputs["paths"]["factor_loadings"],
        args.model_type,
        available_k,
        args.run_name,
        warnings,
    )
    sensitivity.to_csv(paths["sensitivity_similarity"], index=False)

    plot_stability(stability_summary, paths["stability_plot"])
    plot_bar_by_factor(task_summary, "cohen_d_task", "Syllogisms vs Transitive Cohen's d", paths["task_effect_plot"])
    plot_bar_by_factor(task_summary, "corr_rt", "Correlation with response time", paths["rt_corr_plot"])
    plot_permutation_task_effects(permutation, paths["permutation_task_plot"])

    print(f"Run name: {args.run_name}")
    print(f"Model type: {args.model_type}")
    print(f"Candidate k used: {available_k}")
    print(f"Wrote model-selection elbow summary to {paths['model_selection_summary']}")
    print(f"Wrote split-half stability to {paths['split_half']}")
    print(f"Wrote bootstrap stability to {paths['bootstrap']}")
    print(f"Wrote stability summary to {paths['stability_summary']}")
    print(f"Wrote task/behavior summary to {paths['task_summary']}")
    print(f"Wrote permutation tests to {paths['permutation']}")
    print(f"Wrote sensitivity loading similarity to {paths['sensitivity_similarity']}")
    print(f"Warnings: {len(warnings)}")
    for message in warnings:
        print(f"WARNING: {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
