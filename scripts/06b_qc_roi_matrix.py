#!/usr/bin/env python3
"""QC trial-wise Schaefer ROI beta matrices and add sensitivity flags."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils_standardization import get_roi_columns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROI_CSV = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "roi_matrices"
    / "trialwise_roi_betas_schaefer100.csv"
)
DEFAULT_METADATA_CSV = (
    PROJECT_ROOT / "data" / "derivatives" / "roi_matrices" / "metadata_schaefer100.csv"
)
DEFAULT_ROI_LABELS_CSV = (
    PROJECT_ROOT / "data" / "derivatives" / "roi_matrices" / "roi_labels_schaefer100.csv"
)
DEFAULT_QC_METADATA_CSV = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "roi_matrices"
    / "metadata_schaefer100_qc.csv"
)
DEFAULT_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

EXPECTED_N_ROIS = 100
KNOWN_MISSING_RUN = "sub-1026/Syllogisms/run-01"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QC trial-wise ROI beta matrix and write analysis/sensitivity flags."
    )
    parser.add_argument(
        "--roi-csv",
        type=Path,
        default=DEFAULT_ROI_CSV,
        help=f"Wide trial-wise ROI CSV. Default: {DEFAULT_ROI_CSV}",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=DEFAULT_METADATA_CSV,
        help=f"Metadata CSV aligned to ROI rows. Default: {DEFAULT_METADATA_CSV}",
    )
    parser.add_argument(
        "--roi-labels-csv",
        type=Path,
        default=DEFAULT_ROI_LABELS_CSV,
        help=f"ROI labels CSV. Default: {DEFAULT_ROI_LABELS_CSV}",
    )
    parser.add_argument(
        "--out-qc-metadata-csv",
        type=Path,
        default=DEFAULT_QC_METADATA_CSV,
        help=f"QC metadata output. Default: {DEFAULT_QC_METADATA_CSV}",
    )
    parser.add_argument(
        "--out-tables-dir",
        type=Path,
        default=DEFAULT_TABLES_DIR,
        help=f"Directory for QC tables. Default: {DEFAULT_TABLES_DIR}",
    )
    parser.add_argument(
        "--out-figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help=f"Directory for QC figures. Default: {DEFAULT_FIGURES_DIR}",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def read_inputs(
    roi_csv: Path,
    metadata_csv: Path,
    roi_labels_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    if not roi_csv.is_file():
        raise SystemExit(f"ERROR: ROI CSV not found: {roi_csv}")
    if not metadata_csv.is_file():
        raise SystemExit(f"ERROR: metadata CSV not found: {metadata_csv}")
    if not roi_labels_csv.is_file():
        raise SystemExit(f"ERROR: ROI labels CSV not found: {roi_labels_csv}")

    roi_wide = pd.read_csv(roi_csv)
    metadata = pd.read_csv(metadata_csv)
    roi_labels = pd.read_csv(roi_labels_csv)
    roi_cols = get_roi_columns(roi_wide)

    if len(roi_wide) != len(metadata):
        raise SystemExit(
            f"ERROR: ROI rows ({len(roi_wide)}) != metadata rows ({len(metadata)})"
        )
    if len(roi_cols) != EXPECTED_N_ROIS:
        raise SystemExit(
            f"ERROR: expected {EXPECTED_N_ROIS} ROI columns, found {len(roi_cols)}"
        )
    if len(roi_labels) != EXPECTED_N_ROIS:
        logging.warning(
            "ROI labels rows (%s) do not equal expected ROI count (%s)",
            len(roi_labels),
            EXPECTED_N_ROIS,
        )
    return roi_wide, metadata, roi_labels, roi_cols


def numeric_roi_matrix(roi_wide: pd.DataFrame, roi_cols: list[str]) -> np.ndarray:
    roi_numeric = roi_wide.loc[:, roi_cols].apply(pd.to_numeric, errors="coerce")
    return roi_numeric.to_numpy(dtype=float)


def compute_row_qc(values: np.ndarray) -> tuple[pd.DataFrame, dict[str, object]]:
    n_nan = int(np.isnan(values).sum())
    n_inf = int(np.isinf(values).sum())
    finite_values = np.where(np.isfinite(values), values, 0.0)

    all_zero_rows = np.isclose(finite_values, 0.0).all(axis=1)
    all_zero_rois = np.isclose(finite_values, 0.0).all(axis=0)
    variances = np.nanvar(np.where(np.isfinite(values), values, np.nan), axis=0)
    zero_variance_rois = np.isclose(np.nan_to_num(variances, nan=0.0), 0.0)

    row_mean = np.nanmean(np.where(np.isfinite(values), values, np.nan), axis=1)
    row_sd = np.nanstd(np.where(np.isfinite(values), values, np.nan), axis=1, ddof=0)
    row_norm = np.sqrt(np.sum(finite_values**2, axis=1))
    row_abs_max = np.max(np.abs(finite_values), axis=1)

    row_norm_mean = float(np.nanmean(row_norm))
    row_norm_sd = float(np.nanstd(row_norm, ddof=0))
    threshold = row_norm_mean + 3.0 * row_norm_sd
    roi_outlier = row_norm > threshold

    row_qc = pd.DataFrame(
        {
            "row_mean": row_mean,
            "row_sd": row_sd,
            "row_norm": row_norm,
            "row_abs_max": row_abs_max,
            "roi_outlier": roi_outlier,
        }
    )
    summary_bits = {
        "n_nan": n_nan,
        "n_inf": n_inf,
        "n_all_zero_rows": int(all_zero_rows.sum()),
        "n_all_zero_rois": int(all_zero_rois.sum()),
        "n_zero_variance_rois": int(zero_variance_rois.sum()),
        "row_norm_mean": row_norm_mean,
        "row_norm_sd": row_norm_sd,
        "row_norm_threshold": threshold,
    }
    return row_qc, summary_bits


def missing_rt(series: pd.Series) -> pd.Series:
    as_text = series.astype(str).str.strip()
    numeric = pd.to_numeric(series, errors="coerce")
    return as_text.eq("") | as_text.str.lower().isin({"nan", "na", "n/a", "none"}) | numeric.isna()


def add_behavior_flags(metadata: pd.DataFrame, row_qc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    qc = metadata.copy()
    qc["run"] = qc["run"].astype(str).str.zfill(2)
    qc = pd.concat([qc.reset_index(drop=True), row_qc.reset_index(drop=True)], axis=1)

    if "response_time" not in qc.columns:
        qc["response_time"] = ""
    if "accuracy" not in qc.columns:
        qc["accuracy"] = pd.NA

    qc["response_time_numeric"] = pd.to_numeric(qc["response_time"], errors="coerce")
    qc["accuracy_numeric"] = pd.to_numeric(qc["accuracy"], errors="coerce")
    qc["has_missing_rt"] = missing_rt(qc["response_time"])
    qc["incorrect_or_missing"] = qc["accuracy_numeric"].eq(0) | qc["has_missing_rt"]

    behavior = (
        qc.groupby(["subject", "task"], dropna=False)
        .agg(
            n_trials=("subject", "size"),
            accuracy_rate=("accuracy_numeric", "mean"),
            missing_rt_count=("has_missing_rt", "sum"),
            mean_rt=("response_time_numeric", "mean"),
            median_rt=("response_time_numeric", "median"),
        )
        .reset_index()
    )
    behavior["missing_rt_rate"] = behavior["missing_rt_count"] / behavior["n_trials"]
    behavior["behavior_low_accuracy_subject_task"] = behavior["accuracy_rate"] < 0.50
    behavior["behavior_high_missing_rt_subject_task"] = behavior["missing_rt_rate"] > 0.25
    behavior = behavior.loc[
        :,
        [
            "subject",
            "task",
            "n_trials",
            "accuracy_rate",
            "missing_rt_count",
            "missing_rt_rate",
            "mean_rt",
            "median_rt",
            "behavior_low_accuracy_subject_task",
            "behavior_high_missing_rt_subject_task",
        ],
    ]

    qc = qc.merge(
        behavior.loc[
            :,
            [
                "subject",
                "task",
                "accuracy_rate",
                "missing_rt_rate",
                "behavior_low_accuracy_subject_task",
                "behavior_high_missing_rt_subject_task",
            ],
        ],
        on=["subject", "task"],
        how="left",
        validate="many_to_one",
    )
    qc["usable_main"] = ~qc["roi_outlier"]
    qc["usable_behavior_rt"] = (~qc["roi_outlier"]) & (~qc["has_missing_rt"])
    qc["usable_correct_only_sensitivity"] = (~qc["roi_outlier"]) & qc["accuracy_numeric"].eq(1)
    qc["beta_file_relative"] = qc["beta_file"].apply(relative_beta_path) if "beta_file" in qc.columns else ""
    return qc, behavior


def relative_beta_path(value: object) -> str:
    if pd.isna(value) or str(value).strip() == "":
        return ""
    raw = Path(str(value))
    try:
        resolved = raw.resolve()
        return str(resolved.relative_to(PROJECT_ROOT))
    except Exception:
        return "" if raw.is_absolute() else str(raw)


def make_summary(
    *,
    qc_metadata: pd.DataFrame,
    behavior: pd.DataFrame,
    row_summary: dict[str, object],
    n_rois: int,
) -> pd.DataFrame:
    n_trials = len(qc_metadata)
    n_outliers = int(qc_metadata["roi_outlier"].sum())
    n_missing_rt = int(qc_metadata["has_missing_rt"].sum())
    return pd.DataFrame(
        [
            {
                "n_trials": n_trials,
                "n_rois": n_rois,
                "n_subjects": int(qc_metadata["subject"].nunique()),
                "n_tasks": int(qc_metadata["task"].nunique()),
                "n_subject_task_run_combinations": int(
                    qc_metadata[["subject", "task", "run"]].drop_duplicates().shape[0]
                ),
                "n_nan": row_summary["n_nan"],
                "n_inf": row_summary["n_inf"],
                "n_all_zero_rows": row_summary["n_all_zero_rows"],
                "n_all_zero_rois": row_summary["n_all_zero_rois"],
                "n_zero_variance_rois": row_summary["n_zero_variance_rois"],
                "row_norm_mean": row_summary["row_norm_mean"],
                "row_norm_sd": row_summary["row_norm_sd"],
                "row_norm_threshold": row_summary["row_norm_threshold"],
                "n_roi_outlier_trials": n_outliers,
                "prop_roi_outlier_trials": n_outliers / n_trials if n_trials else pd.NA,
                "n_missing_rt_trials": n_missing_rt,
                "prop_missing_rt_trials": n_missing_rt / n_trials if n_trials else pd.NA,
                "n_low_accuracy_subject_task_cells": int(
                    behavior["behavior_low_accuracy_subject_task"].sum()
                ),
                "n_high_missing_rt_subject_task_cells": int(
                    behavior["behavior_high_missing_rt_subject_task"].sum()
                ),
                "known_missing_run": KNOWN_MISSING_RUN,
            }
        ]
    )


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150})


def finish_plot(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_figures(qc_metadata: pd.DataFrame, behavior: pd.DataFrame, figures_dir: Path) -> None:
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(qc_metadata["row_norm"], bins=40, color="#4f7f9f", ax=ax)
    threshold = qc_metadata.loc[qc_metadata["roi_outlier"], "row_norm"].min()
    if pd.notna(threshold):
        ax.axvline(threshold, color="#b84a62", linestyle="--", linewidth=1)
    ax.set_title("ROI Row Norm Distribution")
    ax.set_xlabel("Row L2 norm")
    finish_plot(fig, figures_dir / "roi_row_norm_distribution.png")

    counts = qc_metadata.groupby("subject")["roi_outlier"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=counts, x="subject", y="roi_outlier", color="#b84a62", ax=ax)
    ax.set_title("ROI Outlier Counts by Subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Outlier trials")
    ax.tick_params(axis="x", rotation=45)
    finish_plot(fig, figures_dir / "roi_outlier_counts_by_subject.png")

    plot_behavior_metric(
        behavior,
        metric="accuracy_rate",
        ylabel="Accuracy rate",
        title="Accuracy by Subject and Task",
        path=figures_dir / "accuracy_by_subject_task.png",
    )
    plot_behavior_metric(
        behavior,
        metric="missing_rt_rate",
        ylabel="Missing RT rate",
        title="Missing RT by Subject and Task",
        path=figures_dir / "missing_rt_by_subject_task.png",
    )


def plot_behavior_metric(
    behavior: pd.DataFrame,
    *,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=behavior, x="subject", y=metric, hue="task", palette="Set2", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Subject")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(1.0, float(behavior[metric].max(skipna=True)) * 1.1))
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Task", frameon=True)
    finish_plot(fig, path)


def write_outputs(
    *,
    qc_metadata: pd.DataFrame,
    summary: pd.DataFrame,
    behavior: pd.DataFrame,
    qc_metadata_csv: Path,
    tables_dir: Path,
) -> None:
    qc_metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    qc_metadata.to_csv(qc_metadata_csv, index=False)
    summary.to_csv(tables_dir / "roi_matrix_qc_summary.csv", index=False)
    behavior.to_csv(tables_dir / "subject_task_behavior_flags.csv", index=False)
    qc_metadata[qc_metadata["roi_outlier"]].to_csv(
        tables_dir / "roi_outlier_trials.csv",
        index=False,
    )


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args()

    roi_csv = resolve_path(args.roi_csv)
    metadata_csv = resolve_path(args.metadata_csv)
    roi_labels_csv = resolve_path(args.roi_labels_csv)
    qc_metadata_csv = resolve_path(args.out_qc_metadata_csv)
    tables_dir = resolve_path(args.out_tables_dir)
    figures_dir = resolve_path(args.out_figures_dir)

    roi_wide, metadata, _, roi_cols = read_inputs(roi_csv, metadata_csv, roi_labels_csv)
    values = numeric_roi_matrix(roi_wide, roi_cols)
    row_qc, row_summary = compute_row_qc(values)
    qc_metadata, behavior = add_behavior_flags(metadata, row_qc)
    summary = make_summary(
        qc_metadata=qc_metadata,
        behavior=behavior,
        row_summary=row_summary,
        n_rois=len(roi_cols),
    )

    write_outputs(
        qc_metadata=qc_metadata,
        summary=summary,
        behavior=behavior,
        qc_metadata_csv=qc_metadata_csv,
        tables_dir=tables_dir,
    )
    write_figures(qc_metadata, behavior, figures_dir)

    print(f"Read ROI matrix with {len(qc_metadata)} trials and {len(roi_cols)} ROIs")
    print(f"Wrote QC metadata to {qc_metadata_csv}")
    print(f"Wrote QC tables to {tables_dir}")
    print(f"Wrote QC figures to {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
