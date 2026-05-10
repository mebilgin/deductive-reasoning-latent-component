#!/usr/bin/env python3
"""Create the cross-task projection summary figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = (
    PROJECT_ROOT / "results" / "tables" / "cross_task_projection_metrics_cross_task_projection_fa_k3_perm1000.csv"
)
DEFAULT_BEHAVIOR = (
    PROJECT_ROOT / "results" / "tables" / "cross_task_projected_behavior_cross_task_projection_fa_k3_perm1000.csv"
)
DEFAULT_PERMUTATION = (
    PROJECT_ROOT / "results" / "tables" / "cross_task_permutation_tests_cross_task_projection_fa_k3_perm1000.csv"
)
DEFAULT_OUT_PNG = PROJECT_ROOT / "results" / "figures" / "cross_task_projection_summary.png"
DEFAULT_OUT_PDF = PROJECT_ROOT / "results" / "figures" / "cross_task_projection_summary.pdf"
DEFAULT_OUT_VALUES = PROJECT_ROOT / "results" / "tables" / "cross_task_projection_summary_figure_values.csv"


DIRECTION_ORDER = [
    ("Syllogisms", "Transitive"),
    ("Transitive", "Syllogisms"),
]
DIRECTION_COLORS = {
    "Syllogisms -> Transitive": "#2f6f9f",
    "Transitive -> Syllogisms": "#b45f3c",
}
FACTOR_ORDER = ["factor_01", "factor_02", "factor_03"]
FACTOR_LABELS = {
    "factor_01": "Factor 1",
    "factor_02": "Factor 2",
    "factor_03": "Factor 3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot cross-task projection reconstruction metrics and held-out RT "
            "associations for the two train-test directions."
        )
    )
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--behavior", type=Path, default=DEFAULT_BEHAVIOR)
    parser.add_argument("--permutation", type=Path, default=DEFAULT_PERMUTATION)
    parser.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    parser.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    parser.add_argument("--out-values", type=Path, default=DEFAULT_OUT_VALUES)
    return parser.parse_args()


def direction_label(train_task: str, test_task: str) -> str:
    return f"{train_task} -> {test_task}"


def require_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise SystemExit(f"ERROR: {path} missing required columns: {missing}")


def p_marker(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def load_metrics(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    require_columns(
        frame,
        [
            "train_task",
            "test_task",
            "n_train_trials",
            "n_test_trials",
            "test_reconstruction_r2",
            "test_reconstruction_mse",
        ],
        path,
    )
    frame = frame.copy()
    frame["direction"] = [
        direction_label(train, test) for train, test in zip(frame["train_task"], frame["test_task"])
    ]
    order = [direction_label(train, test) for train, test in DIRECTION_ORDER]
    frame["direction"] = pd.Categorical(frame["direction"], categories=order, ordered=True)
    return frame.sort_values("direction").reset_index(drop=True)


def load_rt_associations(behavior_path: Path, permutation_path: Path) -> pd.DataFrame:
    behavior = pd.read_csv(behavior_path)
    permutation = pd.read_csv(permutation_path)
    require_columns(
        behavior,
        ["train_task", "test_task", "factor", "corr_rt", "p_rt"],
        behavior_path,
    )
    require_columns(
        permutation,
        [
            "train_task",
            "test_task",
            "factor",
            "outcome",
            "observed_effect",
            "empirical_p",
            "n_permutations",
        ],
        permutation_path,
    )
    rt_perm = permutation[permutation["outcome"].astype(str).str.lower().eq("rt")].copy()
    merged = behavior.merge(
        rt_perm[
            [
                "train_task",
                "test_task",
                "factor",
                "observed_effect",
                "empirical_p",
                "n_permutations",
            ]
        ],
        on=["train_task", "test_task", "factor"],
        how="left",
    )
    merged = merged[merged["factor"].isin(FACTOR_ORDER)].copy()
    merged["direction"] = [
        direction_label(train, test) for train, test in zip(merged["train_task"], merged["test_task"])
    ]
    merged["factor_label"] = merged["factor"].map(FACTOR_LABELS)
    direction_categories = [direction_label(train, test) for train, test in DIRECTION_ORDER]
    merged["direction"] = pd.Categorical(merged["direction"], categories=direction_categories, ordered=True)
    merged["factor"] = pd.Categorical(merged["factor"], categories=FACTOR_ORDER, ordered=True)
    merged["permutation_p_marker"] = merged["empirical_p"].map(p_marker)
    return merged.sort_values(["direction", "factor"]).reset_index(drop=True)


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.88", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9)


def plot_metric_bars(
    ax: plt.Axes,
    metrics: pd.DataFrame,
    value_col: str,
    ylabel: str,
    title: str,
    value_format: str,
) -> None:
    x = np.arange(len(metrics))
    colors = [DIRECTION_COLORS[str(direction)] for direction in metrics["direction"]]
    values = metrics[value_col].to_numpy(dtype=float)
    ax.bar(x, values, color=colors, width=0.58)
    ax.set_xticks(x, [str(direction).replace(" -> ", "\n-> ") for direction in metrics["direction"]])
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ymax = max(values) * 1.18 if values.size else 1
    ymin = min(0, np.nanmin(values) * 0.92) if values.size else 0
    ax.set_ylim(ymin, ymax)
    for xpos, value in zip(x, values):
        ax.text(xpos, value + 0.025 * (ymax - ymin), value_format.format(value), ha="center", va="bottom", fontsize=9)
    style_axis(ax)


def plot_rt_associations(ax: plt.Axes, rt: pd.DataFrame) -> None:
    x_base = np.arange(len(FACTOR_ORDER))
    offsets = {
        direction_label("Syllogisms", "Transitive"): -0.10,
        direction_label("Transitive", "Syllogisms"): 0.10,
    }
    for direction in [direction_label(train, test) for train, test in DIRECTION_ORDER]:
        subset = rt[rt["direction"].astype(str).eq(direction)].copy()
        subset = subset.sort_values("factor")
        x = np.array([FACTOR_ORDER.index(str(factor)) for factor in subset["factor"]], dtype=float)
        x = x + offsets[direction]
        y = subset["corr_rt"].to_numpy(dtype=float)
        ax.plot(
            x,
            y,
            marker="o",
            markersize=5.8,
            linewidth=1.8,
            color=DIRECTION_COLORS[direction],
            label=direction,
        )
        for xi, yi, marker in zip(x, y, subset["permutation_p_marker"]):
            if marker:
                offset = 0.012 if yi >= 0 else -0.016
                va = "bottom" if yi >= 0 else "top"
                ax.text(
                    xi,
                    yi + offset,
                    marker,
                    ha="center",
                    va=va,
                    fontsize=9,
                    fontweight="bold",
                    color=DIRECTION_COLORS[direction],
                )
    ax.axhline(0, color="0.25", linestyle="--", linewidth=1.0)
    ax.set_xticks(x_base, [FACTOR_LABELS[factor] for factor in FACTOR_ORDER])
    ax.set_ylabel("Held-out RT association (Pearson r)", fontsize=10)
    ax.set_title("C. Held-out RT associations", fontsize=11, fontweight="bold", loc="left")
    ymin = min(-0.14, float(np.nanmin(rt["corr_rt"])) - 0.05)
    ymax = max(0.26, float(np.nanmax(rt["corr_rt"])) + 0.05)
    ax.set_ylim(ymin, ymax)
    style_axis(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")


def write_values(metrics: pd.DataFrame, rt: pd.DataFrame, path: Path) -> None:
    rows: list[dict[str, object]] = []
    for _, row in metrics.iterrows():
        rows.append(
            {
                "panel": "reconstruction",
                "direction": row["direction"],
                "train_task": row["train_task"],
                "test_task": row["test_task"],
                "factor": "",
                "metric": "test_reconstruction_r2",
                "value": row["test_reconstruction_r2"],
                "p_value": "",
                "p_value_type": "",
                "p_marker": "",
                "n_permutations": "",
                "n_train_trials": row["n_train_trials"],
                "n_test_trials": row["n_test_trials"],
            }
        )
        rows.append(
            {
                "panel": "reconstruction",
                "direction": row["direction"],
                "train_task": row["train_task"],
                "test_task": row["test_task"],
                "factor": "",
                "metric": "test_reconstruction_mse",
                "value": row["test_reconstruction_mse"],
                "p_value": "",
                "p_value_type": "",
                "p_marker": "",
                "n_permutations": "",
                "n_train_trials": row["n_train_trials"],
                "n_test_trials": row["n_test_trials"],
            }
        )
    for _, row in rt.iterrows():
        rows.append(
            {
                "panel": "rt_association",
                "direction": row["direction"],
                "train_task": row["train_task"],
                "test_task": row["test_task"],
                "factor": row["factor"],
                "metric": "pearson_r_corr_rt",
                "value": row["corr_rt"],
                "p_value": row["empirical_p"],
                "p_value_type": "permutation empirical p",
                "p_marker": row["permutation_p_marker"],
                "n_permutations": row["n_permutations"],
                "n_train_trials": "",
                "n_test_trials": "",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    metrics = load_metrics(args.metrics)
    rt = load_rt_associations(args.behavior, args.permutation)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelcolor": "0.15",
            "xtick.color": "0.2",
            "ytick.color": "0.2",
            "text.color": "0.15",
            "figure.dpi": 140,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    plot_metric_bars(
        axes[0],
        metrics,
        "test_reconstruction_r2",
        "Held-out reconstruction R$^2$",
        "A. Cross-task reconstruction R$^2$",
        "{:.3f}",
    )
    plot_metric_bars(
        axes[1],
        metrics,
        "test_reconstruction_mse",
        "Held-out reconstruction MSE",
        "B. Cross-task reconstruction MSE",
        "{:.3f}",
    )
    plot_rt_associations(axes[2], rt)

    fig.suptitle(
        "Cross-Task Projection of FA k=3 Latent Space",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    fig.text(
        0.01,
        -0.03,
        "RT associations are signed Pearson correlations in the held-out task. "
        "Stars use 1,000-permutation empirical p-values: * p<.05, ** p<.01, *** p<.001.",
        fontsize=8.5,
        color="0.25",
    )

    for path in [args.out_png, args.out_pdf]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    write_values(metrics, rt, args.out_values)
    print(f"Wrote {args.out_png}")
    print(f"Wrote {args.out_pdf}")
    print(f"Wrote {args.out_values}")


if __name__ == "__main__":
    main()
