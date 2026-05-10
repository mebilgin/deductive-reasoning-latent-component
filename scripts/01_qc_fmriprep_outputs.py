#!/usr/bin/env python3
"""Summarize fMRIPrep confounds files for motion QC.

Examples
--------
python scripts/01_qc_fmriprep_outputs.py

python scripts/01_qc_fmriprep_outputs.py \
    --fmriprep-root C:/Users/memre/OneDrive/Desktop/p-noroimaging/derivatives \
    --out-summary-csv results/tables/fmriprep_qc_summary.csv \
    --out-figures-dir results/figures
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_FMRIPREP_ROOT = (
    Path.home() / "OneDrive" / "Desktop" / "p-noroimaging" / "derivatives"
)
REPO_FMRIPREP_ROOT = PROJECT_ROOT / "data" / "fmriprep"
DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "results" / "tables" / "fmriprep_qc_summary.csv"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

FD_COLUMN = "framewise_displacement"
STD_DVARS_COLUMN = "std_dvars"
FD_THRESHOLD = 0.5
STD_DVARS_THRESHOLD = 1.5
PASS_MEAN_FD = 0.20
PASS_PROP_FD_GT_05 = 0.05
QUESTIONABLE_MEAN_FD = 0.30
QUESTIONABLE_PROP_FD_GT_05 = 0.15

CONFOUNDS_PATTERN = "*confounds_timeseries.tsv"
BIDS_ENTITY_RE = re.compile(r"(?:^|_)(?P<key>[A-Za-z0-9]+)-(?P<value>[^_]+)")
MISSING_VALUE_STRINGS = ("n/a", "N/A", "na", "NA", "nan", "NaN", "")

SUMMARY_COLUMNS = (
    "subject",
    "task",
    "run",
    "n_volumes",
    "mean_fd",
    "max_fd",
    "n_fd_gt_05",
    "prop_fd_gt_05",
    "mean_std_dvars",
    "max_std_dvars",
    "n_std_dvars_gt_15",
    "n_motion_outliers",
    "qc_status",
    "missing_columns",
    "confounds_file",
)

QC_PALETTE = {
    "PASS": "#3f8f6b",
    "QUESTIONABLE": "#d8902f",
    "FAIL": "#b84a62",
}


def default_fmriprep_root() -> Path:
    if USER_FMRIPREP_ROOT.is_dir():
        return USER_FMRIPREP_ROOT
    return REPO_FMRIPREP_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan fMRIPrep *_confounds_timeseries.tsv files, compute per-run "
            "motion QC metrics, and write one summary CSV plus FD figures."
        )
    )
    parser.add_argument(
        "--fmriprep-root",
        type=Path,
        default=default_fmriprep_root(),
        help=(
            "fMRIPrep derivatives root to scan. "
            f"Default: {default_fmriprep_root()}"
        ),
    )
    parser.add_argument(
        "--out-summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help=f"Output QC summary CSV. Default: {DEFAULT_SUMMARY_CSV}",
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


def parse_bids_entities(path: Path) -> dict[str, str]:
    """Parse simple key-value BIDS entities from a confounds filename."""

    name = path.name
    if name.endswith("_desc-confounds_timeseries.tsv"):
        name = name[: -len("_desc-confounds_timeseries.tsv")]
    elif name.endswith("_confounds_timeseries.tsv"):
        name = name[: -len("_confounds_timeseries.tsv")]

    entities = {
        match.group("key").lower(): match.group("value")
        for match in BIDS_ENTITY_RE.finditer(name)
    }

    if "sub" not in entities:
        for part in path.parts:
            if part.lower().startswith("sub-"):
                entities["sub"] = part.split("-", 1)[1]
                break

    return entities


def canonical_subject(value: str | None) -> str:
    if not value:
        return "sub-unknown"
    return value if value.lower().startswith("sub-") else f"sub-{value}"


def canonical_task(value: str | None) -> str:
    return value or "unknown"


def canonical_run(value: str | None) -> str:
    if not value:
        return "unknown"
    return value.zfill(2) if value.isdigit() else value


def find_confounds_files(fmriprep_root: Path) -> list[Path]:
    return sorted(
        path
        for path in fmriprep_root.rglob(CONFOUNDS_PATTERN)
        if path.is_file() and "confounds_timeseries" in path.name
    )


def numeric_column(frame: pd.DataFrame, column: str) -> pd.Series | None:
    if column not in frame.columns:
        return None
    return pd.to_numeric(frame[column], errors="coerce")


def count_above(series: pd.Series | None, threshold: float) -> int | pd.NA:
    if series is None:
        return pd.NA
    return int((series > threshold).sum())


def mean_or_na(series: pd.Series | None) -> float | pd.NA:
    if series is None:
        return pd.NA
    value = series.mean(skipna=True)
    return pd.NA if pd.isna(value) else float(value)


def max_or_na(series: pd.Series | None) -> float | pd.NA:
    if series is None:
        return pd.NA
    value = series.max(skipna=True)
    return pd.NA if pd.isna(value) else float(value)


def proportion(count: int | pd.NA, denominator: int) -> float | pd.NA:
    if pd.isna(count) or denominator == 0:
        return pd.NA
    return float(count) / float(denominator)


def qc_status(mean_fd: float | pd.NA, prop_fd_gt_05: float | pd.NA) -> str:
    if pd.isna(mean_fd) or pd.isna(prop_fd_gt_05):
        return "FAIL"
    if mean_fd < PASS_MEAN_FD and prop_fd_gt_05 < PASS_PROP_FD_GT_05:
        return "PASS"
    if (
        mean_fd < QUESTIONABLE_MEAN_FD
        and prop_fd_gt_05 < QUESTIONABLE_PROP_FD_GT_05
    ):
        return "QUESTIONABLE"
    return "FAIL"


def count_motion_outliers(frame: pd.DataFrame) -> int:
    motion_columns = [
        column for column in frame.columns if column.lower().startswith("motion_outlier")
    ]
    if not motion_columns:
        return 0

    motion_values = frame[motion_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
    return int((motion_values > 0).any(axis=1).sum())


def empty_fd_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["subject", "task", "run", "volume", "framewise_displacement"]
    )


def make_fd_frame(
    *, subject: str, task: str, run: str, fd: pd.Series | None
) -> pd.DataFrame:
    if fd is None or fd.dropna().empty:
        return empty_fd_frame()

    fd_frame = pd.DataFrame(
        {
            "subject": subject,
            "task": task,
            "run": run,
            "volume": range(1, len(fd) + 1),
            "framewise_displacement": fd,
        }
    )
    return fd_frame.dropna(subset=["framewise_displacement"])


def summarize_confounds(path: Path) -> tuple[dict[str, object], pd.DataFrame]:
    entities = parse_bids_entities(path)
    subject = canonical_subject(entities.get("sub"))
    task = canonical_task(entities.get("task"))
    run = canonical_run(entities.get("run"))

    try:
        confounds = pd.read_csv(
            path,
            sep="\t",
            na_values=MISSING_VALUE_STRINGS,
            low_memory=False,
        )
    except Exception as exc:
        logging.warning("Could not read confounds file %s: %s", path, exc)
        row = {
            "subject": subject,
            "task": task,
            "run": run,
            "n_volumes": 0,
            "mean_fd": pd.NA,
            "max_fd": pd.NA,
            "n_fd_gt_05": pd.NA,
            "prop_fd_gt_05": pd.NA,
            "mean_std_dvars": pd.NA,
            "max_std_dvars": pd.NA,
            "n_std_dvars_gt_15": pd.NA,
            "n_motion_outliers": pd.NA,
            "qc_status": "FAIL",
            "missing_columns": f"read_error: {exc}",
            "confounds_file": str(path),
        }
        return row, empty_fd_frame()

    n_volumes = len(confounds)
    fd = numeric_column(confounds, FD_COLUMN)
    std_dvars = numeric_column(confounds, STD_DVARS_COLUMN)
    n_fd_gt_05 = count_above(fd, FD_THRESHOLD)
    prop_fd_gt_05 = proportion(n_fd_gt_05, n_volumes)

    missing_columns = [
        column
        for column in (FD_COLUMN, STD_DVARS_COLUMN)
        if column not in confounds.columns
    ]

    row = {
        "subject": subject,
        "task": task,
        "run": run,
        "n_volumes": n_volumes,
        "mean_fd": mean_or_na(fd),
        "max_fd": max_or_na(fd),
        "n_fd_gt_05": n_fd_gt_05,
        "prop_fd_gt_05": prop_fd_gt_05,
        "mean_std_dvars": mean_or_na(std_dvars),
        "max_std_dvars": max_or_na(std_dvars),
        "n_std_dvars_gt_15": count_above(std_dvars, STD_DVARS_THRESHOLD),
        "n_motion_outliers": count_motion_outliers(confounds),
        "qc_status": qc_status(mean_or_na(fd), prop_fd_gt_05),
        "missing_columns": "; ".join(missing_columns),
        "confounds_file": str(path),
    }
    return row, make_fd_frame(subject=subject, task=task, run=run, fd=fd)


def sort_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    sorted_summary = summary.copy()
    sorted_summary["subject_sort"] = sorted_summary["subject"].str.extract(r"(\d+)")[0]
    sorted_summary["subject_sort"] = pd.to_numeric(
        sorted_summary["subject_sort"], errors="coerce"
    )
    sorted_summary["run_sort"] = pd.to_numeric(sorted_summary["run"], errors="coerce")
    sorted_summary = sorted_summary.sort_values(
        ["subject_sort", "subject", "task", "run_sort", "run", "confounds_file"],
        kind="stable",
    ).drop(columns=["subject_sort", "run_sort"])
    return sorted_summary[list(SUMMARY_COLUMNS)]


def write_summary(summary: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False)


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def finish_plot(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_empty_plot(path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title)
    ax.set_axis_off()
    finish_plot(fig, path)


def plot_fd_distribution_by_subject(fd_values: pd.DataFrame, path: Path) -> None:
    title = "FD Distribution by Subject"
    if fd_values.empty:
        save_empty_plot(path, title, "No valid framewise displacement values found")
        return

    subjects = sorted(fd_values["subject"].dropna().unique())
    width = max(9.0, 0.55 * len(subjects))
    fig, ax = plt.subplots(figsize=(width, 5.0))
    sns.boxplot(
        data=fd_values,
        x="subject",
        y="framewise_displacement",
        order=subjects,
        color="#8fb9ad",
        fliersize=2,
        linewidth=1,
        ax=ax,
    )
    ax.axhline(FD_THRESHOLD, color="#b84a62", linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Subject")
    ax.set_ylabel("Framewise displacement (mm)")
    ax.tick_params(axis="x", rotation=45)
    finish_plot(fig, path)


def make_run_label(row: pd.Series) -> str:
    return f"{row['subject']} {row['task']} run-{row['run']}"


def plot_fd_by_run(summary: pd.DataFrame, path: Path) -> None:
    title = "FD by Run"
    if summary.empty or summary["mean_fd"].dropna().empty:
        save_empty_plot(path, title, "No valid mean FD values found")
        return

    plot_data = summary.dropna(subset=["mean_fd"]).copy()
    plot_data["run_label"] = plot_data.apply(make_run_label, axis=1)
    plot_data = plot_data.sort_values("mean_fd", ascending=False, kind="stable")

    height = max(5.0, 0.24 * len(plot_data) + 1.8)
    fig, ax = plt.subplots(figsize=(10.0, height))
    y_positions = list(range(len(plot_data)))
    colors = [QC_PALETTE.get(status, "#6f6f6f") for status in plot_data["qc_status"]]

    ax.barh(y_positions, plot_data["mean_fd"], color=colors, alpha=0.9)
    if "max_fd" in plot_data and plot_data["max_fd"].notna().any():
        ax.scatter(
            plot_data["max_fd"],
            y_positions,
            color="#222222",
            s=18,
            alpha=0.65,
            label="Max FD",
            zorder=3,
        )

    ax.axvline(PASS_MEAN_FD, color="#3f8f6b", linestyle="--", linewidth=1)
    ax.axvline(QUESTIONABLE_MEAN_FD, color="#d8902f", linestyle="--", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(plot_data["run_label"])
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("Framewise displacement (mm)")
    ax.set_ylabel("Run")

    status_handles = [
        plt.Line2D([0], [0], color=color, lw=6, label=status)
        for status, color in QC_PALETTE.items()
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(status_handles + handles, [handle.get_label() for handle in status_handles] + labels)
    finish_plot(fig, path)


def write_figures(summary: pd.DataFrame, fd_values: pd.DataFrame, figures_dir: Path) -> None:
    setup_plot_style()
    plot_fd_distribution_by_subject(
        fd_values,
        figures_dir / "fd_distribution_by_subject.png",
    )
    plot_fd_by_run(summary, figures_dir / "fd_by_run.png")


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args()

    fmriprep_root = resolve_path(args.fmriprep_root)
    out_summary_csv = resolve_path(args.out_summary_csv)
    figures_dir = resolve_path(args.out_figures_dir)

    if not fmriprep_root.is_dir():
        raise SystemExit(f"ERROR: --fmriprep-root is not a directory: {fmriprep_root}")

    confounds_files = find_confounds_files(fmriprep_root)
    if not confounds_files:
        logging.warning("No confounds timeseries TSV files found in %s", fmriprep_root)

    rows: list[dict[str, object]] = []
    fd_frames: list[pd.DataFrame] = []
    for path in confounds_files:
        row, fd_frame = summarize_confounds(path)
        rows.append(row)
        if not fd_frame.empty:
            fd_frames.append(fd_frame)

    summary = sort_summary(pd.DataFrame(rows, columns=SUMMARY_COLUMNS))
    fd_values = pd.concat(fd_frames, ignore_index=True) if fd_frames else empty_fd_frame()

    write_summary(summary, out_summary_csv)
    write_figures(summary, fd_values, figures_dir)

    print(f"Scanned {len(confounds_files)} confounds files under {fmriprep_root}")
    print(f"Wrote QC summary to {out_summary_csv}")
    print(f"Wrote FD figures to {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
