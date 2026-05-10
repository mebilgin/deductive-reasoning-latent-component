#!/usr/bin/env python3
"""Summarize behavior from cleaned ds003076 event files.

The main behavior summaries use reasoning trials only. Reaction-time summaries
exclude missing response times, while accuracy is averaged over trials with a
non-missing accuracy value.

Example
-------
python scripts/03_behavior_summary.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVENTS_CSV = (
    PROJECT_ROOT / "data" / "derivatives" / "events_clean" / "all_events_clean.csv"
)
DEFAULT_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

SUMMARY_COLUMNS = (
    "accuracy",
    "mean_rt",
    "median_rt",
    "missing_response_count",
    "valid_trial_count",
    "n_trials",
)

ITEM_COLUMNS = (
    "subject",
    "task",
    "run",
    "trial_index",
    "trial_type_corrected",
    "load",
    "validity",
    "polarity",
    "accuracy",
    "response_time",
    "response_missing",
    "valid_trial",
    "premise1",
    "premise2",
    "premise3",
    "conclusion",
    "stim_file",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute reasoning-trial behavioral summaries and figures from "
            "data/derivatives/events_clean/all_events_clean.csv."
        )
    )
    parser.add_argument(
        "--events-csv",
        type=Path,
        default=DEFAULT_EVENTS_CSV,
        help=f"Clean events CSV from 02_clean_events.py. Default: {DEFAULT_EVENTS_CSV}",
    )
    parser.add_argument(
        "--out-tables-dir",
        type=Path,
        default=DEFAULT_TABLES_DIR,
        help=f"Directory for behavior summary CSV files. Default: {DEFAULT_TABLES_DIR}",
    )
    parser.add_argument(
        "--out-figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help=f"Directory for behavior figures. Default: {DEFAULT_FIGURES_DIR}",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def read_clean_events(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"ERROR: clean events CSV not found: {path}")

    events = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])
    if events.empty:
        logging.warning("Clean events CSV has no rows: %s", path)
        return events

    required_columns = {
        "subject",
        "task",
        "run",
        "trial_index",
        "trial_type_corrected",
        "load",
        "validity",
        "polarity",
        "is_reasoning",
        "accuracy",
        "response_time",
        "premise1",
        "premise2",
        "premise3",
        "conclusion",
        "stim_file",
    }
    missing_columns = sorted(required_columns - set(events.columns))
    if missing_columns:
        raise SystemExit(
            "ERROR: clean events CSV is missing required columns: "
            + ", ".join(missing_columns)
        )

    return events


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def prepare_reasoning_trials(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(columns=list(events.columns) + ["response_missing", "valid_trial"])

    prepared = events.copy()
    prepared["is_reasoning"] = as_bool(prepared["is_reasoning"])
    prepared["accuracy"] = pd.to_numeric(prepared["accuracy"], errors="coerce")
    prepared["response_time"] = pd.to_numeric(prepared["response_time"], errors="coerce")
    prepared["load"] = pd.to_numeric(prepared["load"], errors="coerce").astype("Int64")

    for column in [
        "subject",
        "task",
        "run",
        "trial_type_corrected",
        "validity",
        "polarity",
        "premise1",
        "premise2",
        "premise3",
        "conclusion",
        "stim_file",
    ]:
        prepared[column] = prepared[column].replace("", pd.NA).astype("string")

    prepared["validity"] = prepared["validity"].str.lower()
    prepared["polarity"] = prepared["polarity"].str.lower()

    reasoning = prepared[prepared["is_reasoning"]].copy()
    reasoning["response_missing"] = reasoning["response_time"].isna()
    reasoning["valid_trial"] = reasoning["accuracy"].notna()
    return reasoning


def summarize_group(group: pd.DataFrame) -> pd.Series:
    valid_accuracy = group["accuracy"].dropna()
    valid_rt = group["response_time"].dropna()

    return pd.Series(
        {
            "accuracy": valid_accuracy.mean() if not valid_accuracy.empty else pd.NA,
            "mean_rt": valid_rt.mean() if not valid_rt.empty else pd.NA,
            "median_rt": valid_rt.median() if not valid_rt.empty else pd.NA,
            "missing_response_count": int(group["response_missing"].sum()),
            "valid_trial_count": int(group["valid_trial"].sum()),
            "n_trials": int(len(group)),
        }
    )


def make_summary(reasoning: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    columns = group_columns + list(SUMMARY_COLUMNS)
    if reasoning.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        reasoning.groupby(group_columns, dropna=False)
        .apply(summarize_group, include_groups=False)
        .reset_index()
    )

    for column in SUMMARY_COLUMNS:
        if column not in summary.columns:
            summary[column] = pd.NA

    for column in ["missing_response_count", "valid_trial_count", "n_trials"]:
        summary[column] = pd.to_numeric(summary[column], errors="coerce").astype("Int64")

    return summary.loc[:, columns].sort_values(group_columns).reset_index(drop=True)


def make_item_level(reasoning: pd.DataFrame) -> pd.DataFrame:
    if reasoning.empty:
        return pd.DataFrame(columns=ITEM_COLUMNS)

    item_level = reasoning.copy()
    for column in ITEM_COLUMNS:
        if column not in item_level.columns:
            item_level[column] = pd.NA

    return item_level.loc[:, ITEM_COLUMNS].sort_values(
        ["subject", "task", "run", "trial_index"]
    )


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep="")


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
        }
    )


def save_empty_plot(path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.text(0.5, 0.5, "No reasoning trials available", ha="center", va="center")
    ax.set_title(title)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def finish_plot(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_metric_by_task(
    task_summary: pd.DataFrame,
    *,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
) -> None:
    if task_summary.empty or task_summary[metric].dropna().empty:
        save_empty_plot(path, title)
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.stripplot(
        data=task_summary,
        x="task",
        y=metric,
        color="#2b6cb0",
        alpha=0.65,
        jitter=0.16,
        size=6,
        ax=ax,
    )
    sns.pointplot(
        data=task_summary,
        x="task",
        y=metric,
        color="#111827",
        errorbar="se",
        markers="D",
        linestyles="none",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Task")
    ax.set_ylabel(ylabel)
    if metric == "accuracy":
        ax.set_ylim(0, 1.05)
    finish_plot(fig, path)


def make_load_summary(reasoning: pd.DataFrame) -> pd.DataFrame:
    return make_summary(reasoning, ["subject", "task", "load"])


def plot_metric_by_load(
    load_summary: pd.DataFrame,
    *,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
) -> None:
    if load_summary.empty or load_summary[metric].dropna().empty:
        save_empty_plot(path, title)
        return

    plot_data = load_summary.copy()
    plot_data["load"] = plot_data["load"].astype(str)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.stripplot(
        data=plot_data,
        x="load",
        y=metric,
        hue="task",
        dodge=True,
        alpha=0.5,
        jitter=0.12,
        size=5,
        palette="Set2",
        ax=ax,
    )
    sns.pointplot(
        data=plot_data,
        x="load",
        y=metric,
        hue="task",
        dodge=0.45,
        errorbar="se",
        markers="D",
        linestyles="-",
        palette="dark",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Load")
    ax.set_ylabel(ylabel)
    if metric == "accuracy":
        ax.set_ylim(0, 1.05)

    handles, labels = ax.get_legend_handles_labels()
    unique_handles: list[object] = []
    unique_labels: list[str] = []
    for handle, label in zip(handles, labels):
        if label not in unique_labels:
            unique_handles.append(handle)
            unique_labels.append(label)
    ax.legend(unique_handles, unique_labels, title="Task", frameon=True)
    finish_plot(fig, path)


def write_figures(
    *,
    by_task: pd.DataFrame,
    load_summary: pd.DataFrame,
    figures_dir: Path,
) -> None:
    setup_plot_style()
    plot_metric_by_task(
        by_task,
        metric="mean_rt",
        ylabel="Mean RT (s)",
        title="Reasoning RT by Task",
        path=figures_dir / "rt_by_task.png",
    )
    plot_metric_by_task(
        by_task,
        metric="accuracy",
        ylabel="Accuracy",
        title="Reasoning Accuracy by Task",
        path=figures_dir / "accuracy_by_task.png",
    )
    plot_metric_by_load(
        load_summary,
        metric="mean_rt",
        ylabel="Mean RT (s)",
        title="Reasoning RT by Load",
        path=figures_dir / "rt_by_load.png",
    )
    plot_metric_by_load(
        load_summary,
        metric="accuracy",
        ylabel="Accuracy",
        title="Reasoning Accuracy by Load",
        path=figures_dir / "accuracy_by_load.png",
    )


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args()

    events_csv = resolve_path(args.events_csv)
    tables_dir = resolve_path(args.out_tables_dir)
    figures_dir = resolve_path(args.out_figures_dir)

    events = read_clean_events(events_csv)
    reasoning = prepare_reasoning_trials(events)

    by_subject = make_summary(reasoning, ["subject"])
    by_task = make_summary(reasoning, ["subject", "task"])
    by_condition = make_summary(
        reasoning, ["subject", "task", "load", "validity", "polarity"]
    )
    item_level = make_item_level(reasoning)
    load_summary = make_load_summary(reasoning)

    outputs = {
        "behavior_by_subject.csv": by_subject,
        "behavior_by_task.csv": by_task,
        "behavior_by_condition.csv": by_condition,
        "behavior_item_level.csv": item_level,
    }
    for filename, frame in outputs.items():
        write_csv(frame, tables_dir / filename)

    write_figures(by_task=by_task, load_summary=load_summary, figures_dir=figures_dir)

    print(f"Read {len(events)} cleaned event rows from {events_csv}")
    print(f"Used {len(reasoning)} reasoning rows for behavior summaries")
    print(f"Wrote behavior tables to {tables_dir}")
    print(f"Wrote behavior figures to {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
