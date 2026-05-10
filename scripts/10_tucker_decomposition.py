#!/usr/bin/env python3
"""Secondary Tucker decomposition analyses as convergent evidence.

Tucker decomposition is treated here as a condition-level, multiway sanity check
for the primary FA k=3 result. The script builds subject x task x condition x ROI
tensors, fits low-rank Tucker models, compares ROI components to the primary FA
loadings, and writes descriptive summaries. It does not replace the primary FA
model and does not implement HMM, LLM, Bayesian, or manuscript-level analyses.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

try:
    import tensorly as tl
    from tensorly.decomposition import tucker
    from tensorly.tucker_tensor import tucker_to_tensor
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only when missing locally.
    raise SystemExit(
        "ERROR: tensorly is required for scripts/10_tucker_decomposition.py. "
        "Install it with: python -m pip install tensorly"
    ) from exc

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
DEFAULT_FA_LOADINGS = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "latent_models"
    / "factor_loadings_main_exclude_roi_outliers.csv"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIG_DIR = PROJECT_ROOT / "results" / "figures"
DEFAULT_TENSOR_OUT_DIR = PROJECT_ROOT / "data" / "derivatives" / "tucker"
DEFAULT_RUN_NAME = "tucker_secondary_convergent"
KNOWN_MISSING_RUN = "sub-1026/Syllogisms/run-01"
TASK_LEVELS = ("Syllogisms", "Transitive")
TENSOR_TYPES = ("load", "validity", "polarity", "condition8")
SECONDARY_NOTE = "Tucker is secondary convergent evidence, not the primary model."


@dataclass
class TensorBuild:
    tensor_type: str
    tensor: np.ndarray
    subjects: list[str]
    tasks: list[str]
    conditions: list[str]
    roi_cols: list[str]
    cell_counts: pd.DataFrame
    cell_qc: pd.DataFrame
    fit_allowed: bool
    skip_reason: str


@dataclass
class TuckerFit:
    tensor_type: str
    rank: tuple[int, int, int, int]
    rank_string: str
    core: np.ndarray
    factors: list[np.ndarray]
    reconstruction: np.ndarray
    metrics: dict[str, Any]
    init_id: int


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Run secondary Tucker decomposition analyses on condition-level ROI tensors."
    )
    parser.add_argument("--roi-matrix", type=Path, default=DEFAULT_ROI_MATRIX)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--roi-labels", type=Path, default=DEFAULT_ROI_LABELS)
    parser.add_argument("--fa-loadings", type=Path, default=DEFAULT_FA_LOADINGS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--tensor-out-dir", type=Path, default=DEFAULT_TENSOR_OUT_DIR)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--tensor-types", nargs="+", choices=TENSOR_TYPES, default=list(TENSOR_TYPES))
    parser.add_argument(
        "--exclude-roi-outliers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude roi_outlier trials before tensor construction. Default: true.",
    )
    parser.add_argument("--correct-only", action="store_true")
    parser.add_argument("--exclude-low-accuracy-subject-task", action="store_true")
    parser.add_argument("--exclude-high-missing-rt-subject-task", action="store_true")
    parser.add_argument("--min-trials-per-cell", type=int, default=2)
    parser.add_argument(
        "--rank-grid",
        choices=["small", "default", "custom"],
        default="small",
        help="Rank grid to evaluate. 'default' is the larger grid from the analysis plan.",
    )
    parser.add_argument(
        "--custom-ranks",
        default=None,
        help="Semicolon-separated ranks such as '2,1,1,2;3,2,2,3'. Used when --rank-grid custom.",
    )
    parser.add_argument("--n-random-inits", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def parse_bool_series(series: pd.Series) -> pd.Series:
    """Parse booleans from mixed CSV representations."""

    if series.dtype == bool:
        return series.fillna(False)
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "t"})


def canonical_task(task: Any) -> str:
    text = str(task).lower()
    if "syllog" in text:
        return "Syllogisms"
    if "trans" in text:
        return "Transitive"
    return str(task)


def output_paths(
    out_dir: Path,
    fig_dir: Path,
    tensor_out_dir: Path,
    run_name: str,
    tensor_types: list[str],
) -> list[Path]:
    """Collect run-specific output paths for overwrite protection."""

    paths = [
        out_dir / f"tucker_model_selection_{run_name}.csv",
        out_dir / f"tucker_rank_recommendation_{run_name}.csv",
        out_dir / f"tucker_fa_loading_similarity_{run_name}.csv",
        out_dir / f"tucker_component_interpretation_{run_name}.csv",
        out_dir / f"tucker_manifest_{run_name}.csv",
        fig_dir / f"tucker_model_selection_{run_name}.png",
        fig_dir / f"tucker_roi_fa_similarity_{run_name}.png",
    ]
    for tensor_type in tensor_types:
        paths.extend(
            [
                out_dir / f"tucker_cell_counts_{tensor_type}_{run_name}.csv",
                out_dir / f"tucker_cell_qc_{tensor_type}_{run_name}.csv",
                out_dir / f"tucker_components_subject_{tensor_type}_{run_name}.csv",
                out_dir / f"tucker_components_task_{tensor_type}_{run_name}.csv",
                out_dir / f"tucker_components_condition_{tensor_type}_{run_name}.csv",
                out_dir / f"tucker_components_roi_{tensor_type}_{run_name}.csv",
                fig_dir / f"tucker_task_mode_{tensor_type}_{run_name}.png",
                fig_dir / f"tucker_condition_mode_{tensor_type}_{run_name}.png",
                fig_dir / f"tucker_roi_top_loadings_{tensor_type}_{run_name}.png",
                tensor_out_dir / f"tensor_{tensor_type}_{run_name}.npy",
                tensor_out_dir / f"tensor_{tensor_type}_{run_name}_subject_labels.csv",
                tensor_out_dir / f"tensor_{tensor_type}_{run_name}_task_labels.csv",
                tensor_out_dir / f"tensor_{tensor_type}_{run_name}_condition_labels.csv",
                tensor_out_dir / f"tensor_{tensor_type}_{run_name}_roi_labels.csv",
            ]
        )
    paths.extend(tensor_out_dir.glob(f"core_*_{run_name}.npy"))
    paths.extend(tensor_out_dir.glob(f"reconstructed_*_{run_name}.npy"))
    paths.extend(tensor_out_dir.glob(f"tucker_model_*_{run_name}.pkl"))
    return list(dict.fromkeys(paths))


def ensure_outputs(paths: list[Path], overwrite: bool) -> None:
    """Protect existing outputs unless --overwrite is passed."""

    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise SystemExit(
            "ERROR: Tucker outputs already exist. Pass --overwrite to replace them.\n"
            + "\n".join(str(path) for path in existing)
        )
    if overwrite:
        for path in existing:
            if path.is_file():
                path.unlink()


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Load data and perform basic row/ROI checks."""

    roi_matrix_path = resolve_path(args.roi_matrix)
    metadata_path = resolve_path(args.metadata)
    roi_labels_path = resolve_path(args.roi_labels)
    fa_loadings_path = resolve_path(args.fa_loadings)
    for label, path in [
        ("ROI matrix", roi_matrix_path),
        ("metadata", metadata_path),
        ("ROI labels", roi_labels_path),
        ("FA loadings", fa_loadings_path),
    ]:
        if not path.is_file():
            raise SystemExit(f"ERROR: {label} not found: {path}")

    roi_df = pd.read_csv(roi_matrix_path)
    metadata = pd.read_csv(metadata_path)
    roi_labels = pd.read_csv(roi_labels_path)
    fa_loadings = pd.read_csv(fa_loadings_path)
    roi_cols = get_roi_columns(roi_df)
    if len(roi_df) != len(metadata):
        raise SystemExit(
            f"ERROR: ROI matrix rows ({len(roi_df)}) do not match metadata rows ({len(metadata)})."
        )
    if len(roi_cols) != 100:
        logging.warning("Expected 100 ROI columns, found %s.", len(roi_cols))
    return roi_df, metadata, roi_labels, fa_loadings, roi_cols


def prepare_trial_table(
    roi_df: pd.DataFrame,
    metadata: pd.DataFrame,
    roi_cols: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Combine metadata and ROI values, then apply explicit filters."""

    meta = metadata.reset_index(drop=True).copy()
    for column in [
        "roi_outlier",
        "behavior_low_accuracy_subject_task",
        "behavior_high_missing_rt_subject_task",
    ]:
        if column in meta.columns:
            meta[column] = parse_bool_series(meta[column])
    meta["subject"] = meta["subject"].astype(str)
    meta["task"] = meta["task"].map(canonical_task)
    meta["load_num"] = pd.to_numeric(meta.get("load", np.nan), errors="coerce")
    meta["validity_bool"] = parse_bool_series(meta.get("validity", pd.Series(False, index=meta.index)))
    meta["validity_label"] = np.where(meta["validity_bool"], "true", "false")
    meta["polarity_label"] = meta.get("polarity", pd.Series("", index=meta.index)).astype(str).str.lower()
    meta.loc[~meta["polarity_label"].isin(["affirm", "negate"]), "polarity_label"] = np.nan
    meta["condition8_label"] = (
        meta["load_num"].astype("Int64").astype(str)
        + "_"
        + meta["validity_label"].astype(str)
        + "_"
        + meta["polarity_label"].astype(str)
    )

    include = pd.Series(True, index=meta.index)
    filters: list[str] = []
    if args.exclude_roi_outliers and "roi_outlier" in meta.columns:
        include &= ~meta["roi_outlier"].fillna(False)
        filters.append("roi_outlier == False")
    if args.correct_only:
        accuracy = pd.to_numeric(meta.get("accuracy", np.nan), errors="coerce")
        include &= accuracy.eq(1)
        filters.append("accuracy == 1")
    if args.exclude_low_accuracy_subject_task and "behavior_low_accuracy_subject_task" in meta.columns:
        include &= ~meta["behavior_low_accuracy_subject_task"].fillna(False)
        filters.append("behavior_low_accuracy_subject_task == False")
    if args.exclude_high_missing_rt_subject_task and "behavior_high_missing_rt_subject_task" in meta.columns:
        include &= ~meta["behavior_high_missing_rt_subject_task"].fillna(False)
        filters.append("behavior_high_missing_rt_subject_task == False")

    roi_values = roi_df.loc[:, roi_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    table = pd.concat([meta, roi_values], axis=1)
    table = table.loc[include].reset_index(drop=True)
    counts = {
        "rows_before_filtering": int(len(metadata)),
        "rows_after_filtering": int(len(table)),
        "filters_applied": filters,
    }
    return table, counts


def condition_levels(tensor_type: str) -> list[str]:
    """Return ordered condition levels for one tensor type."""

    if tensor_type == "load":
        return ["2", "3"]
    if tensor_type == "validity":
        return ["true", "false"]
    if tensor_type == "polarity":
        return ["affirm", "negate"]
    if tensor_type == "condition8":
        return [
            "2_true_affirm",
            "3_true_affirm",
            "2_false_affirm",
            "3_false_affirm",
            "2_true_negate",
            "3_true_negate",
            "2_false_negate",
            "3_false_negate",
        ]
    raise ValueError(f"Unsupported tensor_type: {tensor_type}")


def add_condition_column(table: pd.DataFrame, tensor_type: str) -> pd.DataFrame:
    """Add a tensor-specific condition label column."""

    out = table.copy()
    if tensor_type == "load":
        out["condition_level"] = out["load_num"].astype("Int64").astype(str)
    elif tensor_type == "validity":
        out["condition_level"] = out["validity_label"]
    elif tensor_type == "polarity":
        out["condition_level"] = out["polarity_label"]
    elif tensor_type == "condition8":
        out["condition_level"] = out["condition8_label"]
    else:
        raise ValueError(f"Unsupported tensor_type: {tensor_type}")
    return out


def label_table(labels: list[str], column: str) -> pd.DataFrame:
    return pd.DataFrame({f"{column}_index": np.arange(len(labels)), column: labels})


def roi_label_table(roi_labels: pd.DataFrame, roi_cols: list[str]) -> pd.DataFrame:
    """Align ROI labels to ROI columns."""

    labels = roi_labels.copy()
    if "column" not in labels.columns:
        labels["column"] = roi_cols[: len(labels)]
    if "roi_label" not in labels.columns:
        labels["roi_label"] = labels["column"]
    aligned = labels.set_index("column", drop=False).reindex(roi_cols).reset_index(drop=True)
    aligned["roi"] = roi_cols
    aligned["roi_label"] = aligned["roi_label"].fillna(aligned["roi"])
    return aligned[["roi", "roi_label"]]


def build_tensor(
    table: pd.DataFrame,
    roi_cols: list[str],
    roi_labels: pd.DataFrame,
    tensor_type: str,
    min_trials_per_cell: int,
) -> TensorBuild:
    """Build a subject x task x condition x ROI tensor from cell means."""

    data = add_condition_column(table, tensor_type)
    levels = condition_levels(tensor_type)
    data = data[data["condition_level"].isin(levels)].copy()
    subjects = sorted(data["subject"].dropna().astype(str).unique())
    tasks = [task for task in TASK_LEVELS if task in set(data["task"].astype(str))]
    if len(tasks) < 2:
        tasks = sorted(data["task"].dropna().astype(str).unique())

    full_index = pd.MultiIndex.from_product(
        [subjects, tasks, levels],
        names=["subject", "task", "condition_level"],
    )
    counts = (
        data.groupby(["subject", "task", "condition_level"], observed=False)
        .size()
        .reindex(full_index, fill_value=0)
        .rename("n_trials")
        .reset_index()
    )
    means = (
        data.groupby(["subject", "task", "condition_level"], observed=False)[roi_cols]
        .mean()
        .reindex(full_index)
        .reset_index()
    )
    cell_qc = counts.copy()
    cell_qc["missing_cell"] = cell_qc["n_trials"].eq(0)
    cell_qc["low_count_cell"] = cell_qc["n_trials"].lt(min_trials_per_cell)
    cell_qc["tensor_type"] = tensor_type

    tensor = np.full((len(subjects), len(tasks), len(levels), len(roi_cols)), np.nan, dtype=float)
    subject_idx = {value: idx for idx, value in enumerate(subjects)}
    task_idx = {value: idx for idx, value in enumerate(tasks)}
    condition_idx = {value: idx for idx, value in enumerate(levels)}
    for _, row in means.iterrows():
        count = int(counts.loc[
            (counts["subject"].eq(row["subject"]))
            & (counts["task"].eq(row["task"]))
            & (counts["condition_level"].eq(row["condition_level"])),
            "n_trials",
        ].iloc[0])
        if count > 0:
            tensor[
                subject_idx[str(row["subject"])],
                task_idx[str(row["task"])],
                condition_idx[str(row["condition_level"])],
                :,
            ] = row.loc[roi_cols].to_numpy(dtype=float)

    missing_count = int(cell_qc["missing_cell"].sum())
    severe_low_count = int(cell_qc["low_count_cell"].sum())
    fit_allowed = missing_count == 0
    skip_reason = "" if fit_allowed else f"{missing_count} missing subject-task-condition cells; no imputation used."
    if tensor_type == "condition8" and severe_low_count > 0:
        skip_reason = (
            f"{missing_count} missing and {severe_low_count} low-count condition8 cells; "
            "skipped to avoid unstable multiway condition estimates."
        )
        fit_allowed = False

    return TensorBuild(
        tensor_type=tensor_type,
        tensor=tensor,
        subjects=subjects,
        tasks=tasks,
        conditions=levels,
        roi_cols=roi_cols,
        cell_counts=counts.assign(tensor_type=tensor_type),
        cell_qc=cell_qc,
        fit_allowed=fit_allowed,
        skip_reason=skip_reason,
    )


def save_tensor_build(
    build: TensorBuild,
    roi_labels: pd.DataFrame,
    out_dir: Path,
    tensor_out_dir: Path,
    run_name: str,
) -> None:
    """Write tensor construction artifacts."""

    np.save(tensor_out_dir / f"tensor_{build.tensor_type}_{run_name}.npy", build.tensor)
    label_table(build.subjects, "subject").to_csv(
        tensor_out_dir / f"tensor_{build.tensor_type}_{run_name}_subject_labels.csv",
        index=False,
    )
    label_table(build.tasks, "task").to_csv(
        tensor_out_dir / f"tensor_{build.tensor_type}_{run_name}_task_labels.csv",
        index=False,
    )
    label_table(build.conditions, "condition").to_csv(
        tensor_out_dir / f"tensor_{build.tensor_type}_{run_name}_condition_labels.csv",
        index=False,
    )
    roi_label_table(roi_labels, build.roi_cols).to_csv(
        tensor_out_dir / f"tensor_{build.tensor_type}_{run_name}_roi_labels.csv",
        index=False,
    )
    build.cell_counts.to_csv(
        out_dir / f"tucker_cell_counts_{build.tensor_type}_{run_name}.csv",
        index=False,
    )
    build.cell_qc.to_csv(
        out_dir / f"tucker_cell_qc_{build.tensor_type}_{run_name}.csv",
        index=False,
    )


def parse_custom_ranks(custom_ranks: str | None) -> list[tuple[int, int, int, int]]:
    """Parse a semicolon-separated rank list."""

    if not custom_ranks:
        raise SystemExit("ERROR: --custom-ranks is required when --rank-grid custom.")
    ranks: list[tuple[int, int, int, int]] = []
    for item in custom_ranks.split(";"):
        values = tuple(int(value.strip()) for value in item.split(",") if value.strip())
        if len(values) != 4:
            raise SystemExit(f"ERROR: custom rank must have four integers, got: {item}")
        ranks.append(values)
    return ranks


def rank_grid_for_tensor(
    tensor_type: str,
    rank_grid: str,
    custom_ranks: str | None,
) -> list[tuple[int, int, int, int]]:
    """Return ranks for a tensor type."""

    if rank_grid == "custom":
        return parse_custom_ranks(custom_ranks)
    if rank_grid == "small":
        if tensor_type == "condition8":
            return [(2, 1, 2, 2), (2, 2, 2, 3), (3, 2, 3, 3), (4, 2, 3, 4)]
        return [(2, 1, 1, 2), (2, 2, 1, 2), (2, 2, 2, 3), (3, 2, 2, 3), (4, 2, 2, 4)]

    if tensor_type == "condition8":
        return list(itertools.product([2, 3, 4], [1, 2], [2, 3, 4], [2, 3, 4, 5]))
    return list(itertools.product([2, 3, 4], [1, 2], [1, 2], [2, 3, 4, 5]))


def rank_string(rank: tuple[int, int, int, int]) -> str:
    return f"s{rank[0]}_t{rank[1]}_c{rank[2]}_r{rank[3]}"


def valid_rank(rank: tuple[int, int, int, int], shape: tuple[int, int, int, int]) -> bool:
    return all(1 <= value <= dim for value, dim in zip(rank, shape))


def fit_one_tucker(
    tensor: np.ndarray,
    tensor_type: str,
    rank: tuple[int, int, int, int],
    args: argparse.Namespace,
) -> TuckerFit:
    """Fit multiple random Tucker initializations and keep the lowest error."""

    clean_tensor = np.asarray(tensor, dtype=float)
    if np.isnan(clean_tensor).any():
        raise ValueError("Cannot fit Tucker tensor containing missing cells.")

    best: TuckerFit | None = None
    tensor_mean = float(np.mean(clean_tensor))
    total_sse = float(np.sum((clean_tensor - tensor_mean) ** 2))
    tensor_norm = float(np.linalg.norm(clean_tensor))
    for init_id in range(1, max(1, args.n_random_inits) + 1):
        seed = args.random_state + 10_000 * init_id + sum(rank)
        solution = tucker(
            clean_tensor,
            rank=rank,
            init="random",
            random_state=seed,
            n_iter_max=args.max_iter,
            tol=args.tol,
        )
        reconstruction = np.asarray(tucker_to_tensor(solution), dtype=float)
        residual = clean_tensor - reconstruction
        sse = float(np.sum(residual**2))
        mse = float(np.mean(residual**2))
        relative = np.nan if tensor_norm <= 1e-12 else float(np.linalg.norm(residual) / tensor_norm)
        r2 = np.nan if total_sse <= 1e-12 else float(1.0 - sse / total_sse)
        core_norm = float(np.linalg.norm(solution.core))
        n_parameters = int(np.prod(rank) + sum(dim * r for dim, r in zip(clean_tensor.shape, rank)))
        metrics = {
            "tensor_type": tensor_type,
            "rank_string": rank_string(rank),
            "subject_rank": rank[0],
            "task_rank": rank[1],
            "condition_rank": rank[2],
            "roi_rank": rank[3],
            "reconstruction_mse": mse,
            "reconstruction_r2": r2,
            "relative_reconstruction_error": relative,
            "core_norm": core_norm,
            "n_parameters": n_parameters,
            "best_init_id": init_id,
        }
        fit = TuckerFit(
            tensor_type=tensor_type,
            rank=rank,
            rank_string=rank_string(rank),
            core=np.asarray(solution.core),
            factors=[np.asarray(factor) for factor in solution.factors],
            reconstruction=reconstruction,
            metrics=metrics,
            init_id=init_id,
        )
        if best is None or fit.metrics["reconstruction_mse"] < best.metrics["reconstruction_mse"]:
            best = fit
    if best is None:
        raise RuntimeError("No Tucker initialization completed.")
    return best


def save_tucker_fit(fit: TuckerFit, tensor_out_dir: Path, run_name: str) -> None:
    """Write core, model pickle, and small reconstructed tensors."""

    np.save(tensor_out_dir / f"core_{fit.tensor_type}_{fit.rank_string}_{run_name}.npy", fit.core)
    if fit.reconstruction.nbytes <= 50_000_000:
        np.save(
            tensor_out_dir / f"reconstructed_{fit.tensor_type}_{fit.rank_string}_{run_name}.npy",
            fit.reconstruction,
        )
    joblib.dump(
        {
            "tensor_type": fit.tensor_type,
            "rank": fit.rank,
            "rank_string": fit.rank_string,
            "core": fit.core,
            "factors": fit.factors,
            "metrics": fit.metrics,
        },
        tensor_out_dir / f"tucker_model_{fit.tensor_type}_{fit.rank_string}_{run_name}.pkl",
    )


def component_table(
    fit: TuckerFit,
    mode: str,
    labels: list[str],
    label_name: str,
) -> pd.DataFrame:
    """Convert one mode factor matrix to a tidy table."""

    mode_index = {"subject": 0, "task": 1, "condition": 2, "roi": 3}[mode]
    matrix = fit.factors[mode_index]
    rows: list[dict[str, Any]] = []
    for label_idx, label in enumerate(labels):
        for component_idx in range(matrix.shape[1]):
            rows.append(
                {
                    "tensor_type": fit.tensor_type,
                    "rank_string": fit.rank_string,
                    label_name: label,
                    "component": f"{mode}_component_{component_idx + 1:02d}",
                    "component_index": component_idx + 1,
                    "weight": matrix[label_idx, component_idx],
                }
            )
    return pd.DataFrame(rows)


def roi_component_table(fit: TuckerFit, roi_cols: list[str], roi_labels: pd.DataFrame) -> pd.DataFrame:
    """Convert ROI mode factor matrix to a tidy table with labels."""

    labels = roi_label_table(roi_labels, roi_cols)
    matrix = fit.factors[3]
    rows: list[dict[str, Any]] = []
    for roi_idx, roi in enumerate(roi_cols):
        for component_idx in range(matrix.shape[1]):
            rows.append(
                {
                    "tensor_type": fit.tensor_type,
                    "rank_string": fit.rank_string,
                    "roi": roi,
                    "roi_label": labels.loc[roi_idx, "roi_label"],
                    "component": f"roi_component_{component_idx + 1:02d}",
                    "component_index": component_idx + 1,
                    "weight": matrix[roi_idx, component_idx],
                }
            )
    return pd.DataFrame(rows)


def load_fa_matrix(fa_loadings: pd.DataFrame) -> pd.DataFrame:
    """Extract primary FA k=3 ROI loading matrix."""

    subset = fa_loadings.copy()
    if "model_type" in subset.columns:
        subset = subset[subset["model_type"].astype(str).eq("factor_analysis")]
    if "n_factors" in subset.columns:
        subset = subset[pd.to_numeric(subset["n_factors"], errors="coerce").eq(3)]
    if subset.empty:
        raise SystemExit("ERROR: no factor_analysis k=3 loadings found in --fa-loadings.")
    subset = subset.sort_values("roi")
    factor_cols = ["factor_01", "factor_02", "factor_03"]
    return subset.loc[:, ["roi", "roi_label"] + factor_cols].reset_index(drop=True)


def pearson_or_nan(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation with degenerate-vector guards."""

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.std(a[mask]) <= 1e-12 or np.std(b[mask]) <= 1e-12:
        return np.nan
    return float(stats.pearsonr(a[mask], b[mask]).statistic)


def compare_tucker_to_fa(fits: list[TuckerFit], fa_matrix: pd.DataFrame) -> pd.DataFrame:
    """Compare every Tucker ROI component to primary FA factors."""

    fa_cols = ["factor_01", "factor_02", "factor_03"]
    fa_values = fa_matrix.loc[:, fa_cols].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for fit in fits:
        roi_factor = fit.factors[3]
        for component_idx in range(roi_factor.shape[1]):
            correlations: list[float] = []
            for fa_idx, fa_col in enumerate(fa_cols):
                r = pearson_or_nan(roi_factor[:, component_idx], fa_values[:, fa_idx])
                correlations.append(abs(r) if np.isfinite(r) else np.nan)
                rows.append(
                    {
                        "tensor_type": fit.tensor_type,
                        "rank_string": fit.rank_string,
                        "tucker_roi_component": f"roi_component_{component_idx + 1:02d}",
                        "fa_factor": fa_col,
                        "pearson_r": r,
                        "abs_pearson_r": abs(r) if np.isfinite(r) else np.nan,
                        "best_match_flag": False,
                    }
                )
            finite = np.asarray(correlations, dtype=float)
            if np.isfinite(finite).any():
                best_idx = int(np.nanargmax(finite))
                rows[-len(fa_cols) + best_idx]["best_match_flag"] = True
    return pd.DataFrame(rows)


def task_pattern(task_weights: dict[str, float]) -> tuple[str, str]:
    """Classify task mode weights as shared/modulated/unclear."""

    a = task_weights.get("Syllogisms", np.nan)
    b = task_weights.get("Transitive", np.nan)
    if not np.isfinite(a) or not np.isfinite(b):
        return "task_pattern_unavailable", "unclear"
    same_sign = np.sign(a) == np.sign(b) or abs(a) < 1e-12 or abs(b) < 1e-12
    denom = max(abs(a), abs(b), 1e-12)
    balance = min(abs(a), abs(b)) / denom
    if same_sign and balance >= 0.60:
        return "similar_weights_across_tasks", "candidate_shared_task_component"
    if (not same_sign) or balance < 0.40:
        return "opposite_or_unequal_task_weights", "candidate_task_modulated_component"
    return "weak_or_ambiguous_task_difference", "unclear"


def condition_pattern(condition_weights: dict[str, float]) -> tuple[str, str, str]:
    """Classify condition mode weights descriptively."""

    finite = {key: value for key, value in condition_weights.items() if np.isfinite(value)}
    if not finite:
        return "condition_pattern_unavailable", "", "unclear"
    ordered = sorted(finite.items(), key=lambda item: abs(item[1]), reverse=True)
    top_condition = ordered[0][0]
    values = np.asarray(list(finite.values()), dtype=float)
    if len(values) == 2:
        contrast = abs(values[0] - values[1]) / max(abs(values[0]) + abs(values[1]), 1e-12)
    else:
        contrast = (np.nanmax(values) - np.nanmin(values)) / max(np.nanmax(np.abs(values)), 1e-12)
    if contrast >= 0.40:
        return "condition_contrast_or_selectivity", top_condition, "candidate_condition_sensitive_component"
    return "weak_condition_contrast", top_condition, "unclear"


def component_interpretations(
    fits: list[TuckerFit],
    builds: dict[str, TensorBuild],
) -> pd.DataFrame:
    """Create descriptive task/condition labels for each fitted Tucker model."""

    rows: list[dict[str, Any]] = []
    for fit in fits:
        build = builds[fit.tensor_type]
        max_components = max(fit.factors[1].shape[1], fit.factors[2].shape[1])
        for component_idx in range(max_components):
            task_weights = (
                {
                    task: float(fit.factors[1][task_idx, component_idx])
                    for task_idx, task in enumerate(build.tasks)
                }
                if component_idx < fit.factors[1].shape[1]
                else {}
            )
            condition_weights = (
                {
                    condition: float(fit.factors[2][condition_idx, component_idx])
                    for condition_idx, condition in enumerate(build.conditions)
                }
                if component_idx < fit.factors[2].shape[1]
                else {}
            )
            task_summary, task_label = task_pattern(task_weights)
            condition_summary, top_condition, condition_label = condition_pattern(condition_weights)
            if condition_label == "candidate_condition_sensitive_component":
                interpretation = condition_label
            elif task_label in {"candidate_shared_task_component", "candidate_task_modulated_component"}:
                interpretation = task_label
            else:
                interpretation = "unclear"
            rows.append(
                {
                    "tensor_type": fit.tensor_type,
                    "rank_string": fit.rank_string,
                    "component_index": component_idx + 1,
                    "task_component": f"task_component_{component_idx + 1:02d}"
                    if component_idx < fit.factors[1].shape[1]
                    else "",
                    "condition_component": f"condition_component_{component_idx + 1:02d}"
                    if component_idx < fit.factors[2].shape[1]
                    else "",
                    "task_weights_json": json.dumps(task_weights, sort_keys=True),
                    "condition_weights_json": json.dumps(condition_weights, sort_keys=True),
                    "task_summary": task_summary,
                    "condition_summary": condition_summary,
                    "top_condition_level": top_condition,
                    "interpretation_label": interpretation,
                }
            )
    return pd.DataFrame(rows)


def recommend_ranks(selection: pd.DataFrame, fits: list[TuckerFit]) -> pd.DataFrame:
    """Recommend compact Tucker ranks without treating reconstruction as final truth."""

    rows: list[dict[str, Any]] = []
    fit_lookup = {(fit.tensor_type, fit.rank_string): fit for fit in fits}
    for tensor_type, group in selection.groupby("tensor_type", sort=False):
        fitted = group.dropna(subset=["reconstruction_r2"]).copy()
        if fitted.empty:
            continue
        max_r2 = float(fitted["reconstruction_r2"].max())
        candidates = fitted[fitted["reconstruction_r2"].ge(max_r2 - 0.02)].copy()
        if candidates.empty:
            candidates = fitted.copy()
        candidates = candidates.sort_values(["n_parameters", "relative_reconstruction_error"])
        chosen = candidates.iloc[0]
        fit = fit_lookup.get((tensor_type, str(chosen["rank_string"])))
        roi_non_degenerate = True
        task_condition_non_degenerate = True
        if fit is not None:
            roi_non_degenerate = bool(np.all(np.std(fit.factors[3], axis=0) > 1e-8))
            task_condition_non_degenerate = bool(
                np.all(np.std(fit.factors[1], axis=0) > 1e-8)
                and np.all(np.std(fit.factors[2], axis=0) > 1e-8)
            )
        rows.append(
            {
                "tensor_type": tensor_type,
                "recommended_rank_string": chosen["rank_string"],
                "reconstruction_r2": chosen["reconstruction_r2"],
                "relative_reconstruction_error": chosen["relative_reconstruction_error"],
                "n_parameters": int(chosen["n_parameters"]),
                "max_reconstruction_r2_in_grid": max_r2,
                "roi_components_non_degenerate": roi_non_degenerate,
                "task_condition_modes_non_degenerate": task_condition_non_degenerate,
                "recommendation_rule": (
                    "lowest-parameter model within 0.02 R2 of best grid solution; "
                    "intended as descriptive secondary evidence only"
                ),
            }
        )
    return pd.DataFrame(rows)


def write_component_tables(
    fits: list[TuckerFit],
    builds: dict[str, TensorBuild],
    roi_labels: pd.DataFrame,
    out_dir: Path,
    run_name: str,
) -> None:
    """Write mode component CSVs, grouped by tensor type."""

    for tensor_type, tensor_fits in itertools.groupby(sorted(fits, key=lambda f: f.tensor_type), key=lambda f: f.tensor_type):
        tensor_fits = list(tensor_fits)
        build = builds[tensor_type]
        pd.concat(
            [component_table(fit, "subject", build.subjects, "subject") for fit in tensor_fits],
            ignore_index=True,
        ).to_csv(out_dir / f"tucker_components_subject_{tensor_type}_{run_name}.csv", index=False)
        pd.concat(
            [component_table(fit, "task", build.tasks, "task") for fit in tensor_fits],
            ignore_index=True,
        ).to_csv(out_dir / f"tucker_components_task_{tensor_type}_{run_name}.csv", index=False)
        pd.concat(
            [component_table(fit, "condition", build.conditions, "condition") for fit in tensor_fits],
            ignore_index=True,
        ).to_csv(out_dir / f"tucker_components_condition_{tensor_type}_{run_name}.csv", index=False)
        pd.concat(
            [roi_component_table(fit, build.roi_cols, roi_labels) for fit in tensor_fits],
            ignore_index=True,
        ).to_csv(out_dir / f"tucker_components_roi_{tensor_type}_{run_name}.csv", index=False)


def plot_model_selection(selection: pd.DataFrame, path: Path) -> None:
    if selection.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for tensor_type, group in selection.groupby("tensor_type", sort=False):
        group = group.sort_values("n_parameters")
        ax.plot(group["n_parameters"], group["reconstruction_r2"], marker="o", label=tensor_type)
    ax.set_xlabel("Approximate number of parameters")
    ax.set_ylabel("Reconstruction R2")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def selected_fit_for_tensor(fits: list[TuckerFit], recommendations: pd.DataFrame, tensor_type: str) -> TuckerFit | None:
    tensor_fits = [fit for fit in fits if fit.tensor_type == tensor_type]
    if not tensor_fits:
        return None
    rec = recommendations[recommendations["tensor_type"].eq(tensor_type)]
    if rec.empty:
        return tensor_fits[0]
    rank = str(rec.iloc[0]["recommended_rank_string"])
    for fit in tensor_fits:
        if fit.rank_string == rank:
            return fit
    return tensor_fits[0]


def plot_mode_matrix(
    matrix: np.ndarray,
    x_labels: list[str],
    title: str,
    path: Path,
) -> None:
    if matrix.size == 0:
        return
    fig, ax = plt.subplots(figsize=(max(5, matrix.shape[1] * 1.2), max(3, matrix.shape[0] * 0.6)))
    im = ax.imshow(matrix, aspect="auto", cmap="coolwarm")
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels([f"C{idx + 1}" for idx in range(matrix.shape[1])])
    ax.set_yticks(np.arange(len(x_labels)))
    ax.set_yticklabels(x_labels)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_roi_top_loadings(fit: TuckerFit, roi_cols: list[str], roi_labels: pd.DataFrame, path: Path) -> None:
    labels = roi_label_table(roi_labels, roi_cols)
    matrix = fit.factors[3]
    component_count = min(matrix.shape[1], 3)
    fig, axes = plt.subplots(component_count, 1, figsize=(8, 3 * component_count))
    if component_count == 1:
        axes = [axes]
    for idx, ax in enumerate(axes):
        values = matrix[:, idx]
        order = np.argsort(np.abs(values))[-12:]
        ax.barh(np.arange(len(order)), values[order])
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(labels.loc[order, "roi_label"], fontsize=7)
        ax.set_title(f"ROI component {idx + 1:02d}")
        ax.axvline(0, color="0.2", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_fa_similarity(similarity: pd.DataFrame, path: Path) -> None:
    if similarity.empty:
        return
    best = similarity[similarity["best_match_flag"]].copy()
    if best.empty:
        best = similarity.copy()
    best["label"] = best["tensor_type"] + "\n" + best["rank_string"] + "\n" + best["tucker_roi_component"]
    pivot = best.pivot_table(
        index="label",
        columns="fa_factor",
        values="abs_pearson_r",
        aggfunc="max",
    ).fillna(0)
    fig, ax = plt.subplots(figsize=(6, max(4, len(pivot) * 0.35)))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=6)
    ax.set_title("Tucker ROI component similarity to FA k=3")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def make_manifest(
    args: argparse.Namespace,
    counts: dict[str, Any],
    attempted: list[str],
    fitted: list[str],
    skipped: dict[str, str],
    warnings_list: list[str],
) -> pd.DataFrame:
    """Write reproducibility and caveat metadata."""

    return pd.DataFrame(
        [
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "run_name": args.run_name,
                "roi_matrix": str(resolve_path(args.roi_matrix)),
                "metadata": str(resolve_path(args.metadata)),
                "roi_labels": str(resolve_path(args.roi_labels)),
                "fa_loadings": str(resolve_path(args.fa_loadings)),
                "filters_applied": json.dumps(counts["filters_applied"]),
                "rows_before_filtering": counts["rows_before_filtering"],
                "rows_after_filtering": counts["rows_after_filtering"],
                "tensor_types_attempted": " ".join(attempted),
                "tensor_types_successfully_fitted": " ".join(fitted),
                "tensor_types_skipped_and_why": json.dumps(skipped, sort_keys=True),
                "min_trials_per_cell": args.min_trials_per_cell,
                "rank_grid": args.rank_grid,
                "custom_ranks": args.custom_ranks,
                "n_random_inits": args.n_random_inits,
                "max_iter": args.max_iter,
                "known_missing_run_note": KNOWN_MISSING_RUN,
                "secondary_evidence_note": SECONDARY_NOTE,
                "warnings": " | ".join(warnings_list),
            }
        ]
    )


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    if args.min_trials_per_cell < 1:
        raise SystemExit("ERROR: --min-trials-per-cell must be >= 1.")
    if args.n_random_inits < 1:
        raise SystemExit("ERROR: --n-random-inits must be >= 1.")

    out_dir = resolve_path(args.out_dir)
    fig_dir = resolve_path(args.fig_dir)
    tensor_out_dir = resolve_path(args.tensor_out_dir)
    paths = output_paths(out_dir, fig_dir, tensor_out_dir, args.run_name, args.tensor_types)
    ensure_outputs(paths, args.overwrite)

    roi_df, metadata, roi_labels, fa_loadings, roi_cols = load_inputs(args)
    trial_table, counts = prepare_trial_table(roi_df, metadata, roi_cols, args)
    warnings_list: list[str] = []
    builds: dict[str, TensorBuild] = {}
    fits: list[TuckerFit] = []
    skipped: dict[str, str] = {}

    for tensor_type in args.tensor_types:
        build = build_tensor(trial_table, roi_cols, roi_labels, tensor_type, args.min_trials_per_cell)
        builds[tensor_type] = build
        save_tensor_build(build, roi_labels, out_dir, tensor_out_dir, args.run_name)
        low_count = int(build.cell_qc["low_count_cell"].sum())
        missing = int(build.cell_qc["missing_cell"].sum())
        if low_count:
            warnings_list.append(f"{tensor_type}: {low_count} cells below min_trials_per_cell.")
        if missing:
            warnings_list.append(f"{tensor_type}: {missing} missing cells; no imputation used.")
        if not build.fit_allowed:
            skipped[tensor_type] = build.skip_reason or "fit not allowed by tensor QC"
            continue

        ranks = rank_grid_for_tensor(tensor_type, args.rank_grid, args.custom_ranks)
        valid_ranks = [rank for rank in ranks if valid_rank(rank, build.tensor.shape)]
        if not valid_ranks:
            skipped[tensor_type] = f"No valid ranks for tensor shape {build.tensor.shape}."
            continue
        for rank in valid_ranks:
            logging.info("Fitting %s rank=%s", tensor_type, rank)
            fit = fit_one_tucker(build.tensor, tensor_type, rank, args)
            fits.append(fit)
            save_tucker_fit(fit, tensor_out_dir, args.run_name)

    if fits:
        selection = pd.DataFrame([fit.metrics for fit in fits])
    else:
        selection = pd.DataFrame(
            columns=[
                "tensor_type",
                "rank_string",
                "subject_rank",
                "task_rank",
                "condition_rank",
                "roi_rank",
                "reconstruction_mse",
                "reconstruction_r2",
                "relative_reconstruction_error",
                "core_norm",
                "n_parameters",
                "best_init_id",
            ]
        )
    selection.to_csv(out_dir / f"tucker_model_selection_{args.run_name}.csv", index=False)

    recommendations = recommend_ranks(selection, fits)
    recommendations.to_csv(out_dir / f"tucker_rank_recommendation_{args.run_name}.csv", index=False)
    if fits:
        write_component_tables(fits, builds, roi_labels, out_dir, args.run_name)
        fa_matrix = load_fa_matrix(fa_loadings)
        similarity = compare_tucker_to_fa(fits, fa_matrix)
        interpretation = component_interpretations(fits, builds)
    else:
        similarity = pd.DataFrame()
        interpretation = pd.DataFrame()
    similarity.to_csv(out_dir / f"tucker_fa_loading_similarity_{args.run_name}.csv", index=False)
    interpretation.to_csv(out_dir / f"tucker_component_interpretation_{args.run_name}.csv", index=False)

    plot_model_selection(selection, fig_dir / f"tucker_model_selection_{args.run_name}.png")
    plot_fa_similarity(similarity, fig_dir / f"tucker_roi_fa_similarity_{args.run_name}.png")
    for tensor_type in args.tensor_types:
        fit = selected_fit_for_tensor(fits, recommendations, tensor_type)
        if fit is None:
            continue
        build = builds[tensor_type]
        plot_mode_matrix(
            fit.factors[1],
            build.tasks,
            f"{tensor_type} task mode ({fit.rank_string})",
            fig_dir / f"tucker_task_mode_{tensor_type}_{args.run_name}.png",
        )
        plot_mode_matrix(
            fit.factors[2],
            build.conditions,
            f"{tensor_type} condition mode ({fit.rank_string})",
            fig_dir / f"tucker_condition_mode_{tensor_type}_{args.run_name}.png",
        )
        plot_roi_top_loadings(
            fit,
            build.roi_cols,
            roi_labels,
            fig_dir / f"tucker_roi_top_loadings_{tensor_type}_{args.run_name}.png",
        )

    fitted_tensor_types = sorted({fit.tensor_type for fit in fits})
    manifest = make_manifest(
        args,
        counts,
        args.tensor_types,
        fitted_tensor_types,
        skipped,
        warnings_list,
    )
    manifest.to_csv(out_dir / f"tucker_manifest_{args.run_name}.csv", index=False)

    print(f"Run name: {args.run_name}")
    print(f"Rows after filters: {counts['rows_after_filtering']}")
    print(f"Tensor types attempted: {args.tensor_types}")
    print(f"Tensor types fitted: {fitted_tensor_types}")
    print(f"Skipped tensors: {json.dumps(skipped, sort_keys=True)}")
    print(f"Wrote model selection to {out_dir / f'tucker_model_selection_{args.run_name}.csv'}")
    print(f"Wrote rank recommendations to {out_dir / f'tucker_rank_recommendation_{args.run_name}.csv'}")
    print(f"Wrote FA similarity to {out_dir / f'tucker_fa_loading_similarity_{args.run_name}.csv'}")
    print(f"Wrote component interpretation to {out_dir / f'tucker_component_interpretation_{args.run_name}.csv'}")
    print(f"Wrote manifest to {out_dir / f'tucker_manifest_{args.run_name}.csv'}")
    print(f"Warnings: {len(warnings_list)}")
    for message in warnings_list:
        print(f"WARNING: {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
