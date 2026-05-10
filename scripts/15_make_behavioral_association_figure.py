#!/usr/bin/env python3
"""Create behavioral association coefficient figures for latent factors."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COEFFICIENTS = PROJECT_ROOT / "results" / "tables" / "behavioral_model_coefficients_focused.csv"
DEFAULT_OUT_PNG = PROJECT_ROOT / "results" / "figures" / "behavioral_association_factor_coefficients.png"
DEFAULT_OUT_PDF = PROJECT_ROOT / "results" / "figures" / "behavioral_association_factor_coefficients.pdf"
DEFAULT_OUT_VALUES = (
    PROJECT_ROOT / "results" / "tables" / "behavioral_association_factor_coefficients_figure_values.csv"
)

OUTCOME_ORDER = ["RT_log_response_time", "Accuracy_binomial"]
OUTCOME_LABELS = {
    "RT_log_response_time": "RT coefficient (log response time)",
    "Accuracy_binomial": "Accuracy coefficient (log odds)",
}
PANEL_TITLES = {
    "RT_log_response_time": "A. Response time associations",
    "Accuracy_binomial": "B. Accuracy associations",
}
TERM_LABELS = {
    "main": "Factor main effect",
    "task_interaction": "Factor x Transitive",
}
TERM_COLORS = {
    "main": "#2f6f9f",
    "task_interaction": "#b45f3c",
}
TERM_MARKERS = {
    "main": "o",
    "task_interaction": "s",
}
FACTOR_LABELS = {
    1: "Factor 1",
    2: "Factor 2",
    3: "Factor 3",
}

MAIN_RE = re.compile(r"^z_factor_(?P<idx>\d{2})$")
INTERACTION_RE = re.compile(r"^z_factor_(?P<idx>\d{2}):C\(task_cat\)\[T\.Transitive\]$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot RT and accuracy factor coefficients from the combined "
            "factor-augmented behavioral model, using 95% confidence intervals."
        )
    )
    parser.add_argument("--coefficients", type=Path, default=DEFAULT_COEFFICIENTS)
    parser.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    parser.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    parser.add_argument("--out-values", type=Path, default=DEFAULT_OUT_VALUES)
    return parser.parse_args()


def require_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise SystemExit(f"ERROR: {path} missing required columns: {missing}")


def term_info(term: str) -> tuple[int | None, str | None]:
    main = MAIN_RE.match(term)
    if main:
        return int(main.group("idx")), "main"
    interaction = INTERACTION_RE.match(term)
    if interaction:
        return int(interaction.group("idx")), "task_interaction"
    return None, None


def load_plot_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    require_columns(
        frame,
        [
            "outcome",
            "model_category",
            "model_name",
            "factor",
            "term",
            "estimate",
            "std_error",
            "p_value",
            "conf_low",
            "conf_high",
            "coefficient_scale",
            "estimator",
            "se_type",
            "n_observations",
            "n_subjects",
        ],
        path,
    )
    subset = frame[
        frame["model_category"].eq("factor_augmented")
        & frame["model_name"].eq("combined")
        & frame["factor"].eq("all")
        & frame["outcome"].isin(OUTCOME_ORDER)
    ].copy()
    rows: list[dict[str, object]] = []
    for _, row in subset.iterrows():
        factor_idx, term_type = term_info(str(row["term"]))
        if factor_idx is None or term_type is None:
            continue
        rows.append(
            {
                "outcome": row["outcome"],
                "outcome_label": OUTCOME_LABELS[row["outcome"]],
                "panel_title": PANEL_TITLES[row["outcome"]],
                "factor_index": factor_idx,
                "factor_label": FACTOR_LABELS.get(factor_idx, f"Factor {factor_idx}"),
                "term_type": term_type,
                "term_label": TERM_LABELS[term_type],
                "term": row["term"],
                "estimate": float(row["estimate"]),
                "std_error": float(row["std_error"]),
                "conf_low": float(row["conf_low"]),
                "conf_high": float(row["conf_high"]),
                "p_value": float(row["p_value"]),
                "coefficient_scale": row["coefficient_scale"],
                "estimator": row["estimator"],
                "se_type": row["se_type"],
                "n_observations": int(row["n_observations"]),
                "n_subjects": int(row["n_subjects"]),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("ERROR: no combined factor coefficient rows found.")
    out["outcome"] = pd.Categorical(out["outcome"], categories=OUTCOME_ORDER, ordered=True)
    out["term_type"] = pd.Categorical(out["term_type"], categories=["main", "task_interaction"], ordered=True)
    return out.sort_values(["outcome", "factor_index", "term_type"]).reset_index(drop=True)


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="0.88", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9)


def p_label(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def plot_outcome(ax: plt.Axes, data: pd.DataFrame, outcome: str) -> None:
    subset = data[data["outcome"].astype(str).eq(outcome)].copy()
    factors = sorted(subset["factor_index"].unique(), reverse=True)
    y_base = {factor: pos for pos, factor in enumerate(factors)}
    offsets = {"main": 0.16, "task_interaction": -0.16}

    for term_type in ["main", "task_interaction"]:
        term_subset = subset[subset["term_type"].astype(str).eq(term_type)].copy()
        term_subset = term_subset.sort_values("factor_index", ascending=False)
        x = term_subset["estimate"].to_numpy(dtype=float)
        y = np.array(
            [y_base[int(idx)] + offsets[term_type] for idx in term_subset["factor_index"]],
            dtype=float,
        )
        xerr = np.vstack(
            [
                x - term_subset["conf_low"].to_numpy(dtype=float),
                term_subset["conf_high"].to_numpy(dtype=float) - x,
            ]
        )
        ax.errorbar(
            x,
            y,
            xerr=xerr,
            fmt=TERM_MARKERS[term_type],
            markersize=5.8,
            linewidth=0,
            elinewidth=1.4,
            capsize=3.0,
            color=TERM_COLORS[term_type],
            label=TERM_LABELS[term_type],
            zorder=3,
        )
        for xi, yi, p in zip(x, y, term_subset["p_value"].to_numpy(dtype=float)):
            label = p_label(p)
            if label:
                x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
                ax.text(
                    xi + 0.02 * x_span,
                    yi,
                    label,
                    va="center",
                    ha="left",
                    fontsize=9,
                    color=TERM_COLORS[term_type],
                    fontweight="bold",
                )

    ax.axvline(0, color="0.25", linewidth=1.0, linestyle="--")
    ax.set_yticks([y_base[factor] for factor in factors], [FACTOR_LABELS[factor] for factor in factors])
    ax.set_xlabel(OUTCOME_LABELS[outcome], fontsize=10)
    ax.set_title(PANEL_TITLES[outcome], fontsize=11, fontweight="bold", loc="left")
    style_axis(ax)


def write_values(data: pd.DataFrame, path: Path) -> None:
    out = data.copy()
    out["ci_type"] = "95% CI"
    out["p_marker"] = out["p_value"].map(p_label)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    data = load_plot_data(args.coefficients)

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
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)
    plot_outcome(axes[0], data, "RT_log_response_time")
    plot_outcome(axes[1], data, "Accuracy_binomial")

    axes[0].set_xlim(-0.09, 0.13)
    axes[1].set_xlim(-1.05, 0.88)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels, frameon=False, fontsize=9, loc="lower right")

    fig.suptitle(
        "Behavioral Associations of Latent Factors",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    fig.text(
        0.01,
        -0.03,
        "Points are combined factor-augmented model coefficients with 95% CI. "
        "Main effects use Syllogisms as the reference task; interaction terms are Transitive differences. "
        "* p<.05, ** p<.01, *** p<.001.",
        fontsize=8.5,
        color="0.25",
    )

    for path in [args.out_png, args.out_pdf]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    write_values(data, args.out_values)
    print(f"Wrote {args.out_png}")
    print(f"Wrote {args.out_pdf}")
    print(f"Wrote {args.out_values}")


if __name__ == "__main__":
    main()
