#!/usr/bin/env python3
"""Create the combined model-selection figure for the latent analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTION_CSV = PROJECT_ROOT / "results" / "tables" / "model_selection_fa_pca_k_summary_main.csv"
DEFAULT_STABILITY_CSV = (
    PROJECT_ROOT / "results" / "tables" / "factor_stability_summary_main_exclude_roi_outliers_perm1000.csv"
)
DEFAULT_OUT_PNG = PROJECT_ROOT / "results" / "figures" / "model_selection_fa_pca_k_stability.png"
DEFAULT_OUT_PDF = PROJECT_ROOT / "results" / "figures" / "model_selection_fa_pca_k_stability.pdf"
DEFAULT_OUT_VALUES = PROJECT_ROOT / "results" / "tables" / "model_selection_fa_pca_k_stability_figure_values.csv"


MODEL_LABELS = {
    "factor_analysis": "FA",
    "pca": "PCA",
}
MODEL_COLORS = {
    "factor_analysis": "#2f6f9f",
    "pca": "#b45f3c",
}
STABILITY_COLORS = {
    "split_half": "#3f7f5f",
    "bootstrap": "#8f5aa8",
}
K_ORDER = [1, 2, 3, 4, 5, 6, 8, 10]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a three-panel model-selection figure showing FA/PCA CV R^2, "
            "FA/PCA CV MSE, and FA k=3 vs k=4 stability."
        )
    )
    parser.add_argument("--selection-csv", type=Path, default=DEFAULT_SELECTION_CSV)
    parser.add_argument("--stability-csv", type=Path, default=DEFAULT_STABILITY_CSV)
    parser.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    parser.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    parser.add_argument("--out-values", type=Path, default=DEFAULT_OUT_VALUES)
    return parser.parse_args()


def require_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise SystemExit(f"ERROR: {path} missing required columns: {missing}")


def load_selection(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    require_columns(
        frame,
        [
            "model_type",
            "n_factors",
            "cv_r2_mean",
            "cv_r2_sd",
            "cv_mse_mean",
            "cv_mse_sd",
            "n_failed_folds",
        ],
        path,
    )
    frame = frame.copy()
    frame["n_factors"] = pd.to_numeric(frame["n_factors"], errors="coerce").astype("Int64")
    frame = frame[frame["n_factors"].isin(K_ORDER)].copy()
    frame["model_label"] = frame["model_type"].map(MODEL_LABELS).fillna(frame["model_type"])
    return frame.sort_values(["model_type", "n_factors"]).reset_index(drop=True)


def load_stability(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    require_columns(
        frame,
        [
            "model_type",
            "n_factors",
            "mean_split_half_congruence",
            "sd_split_half_congruence",
            "mean_bootstrap_congruence",
            "sd_bootstrap_congruence",
            "suggested_stability_flag",
        ],
        path,
    )
    frame = frame.copy()
    frame["n_factors"] = pd.to_numeric(frame["n_factors"], errors="coerce").astype("Int64")
    frame = frame[
        frame["model_type"].eq("factor_analysis") & frame["n_factors"].isin([3, 4])
    ].copy()
    return frame.sort_values("n_factors").reset_index(drop=True)


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.88", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9)


def plot_cv_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    mean_col: str,
    sd_col: str,
    ylabel: str,
    title: str,
) -> None:
    for model_type in ["factor_analysis", "pca"]:
        subset = data[data["model_type"].eq(model_type)].sort_values("n_factors")
        if subset.empty:
            continue
        x = subset["n_factors"].astype(int).to_numpy()
        y = subset[mean_col].to_numpy(dtype=float)
        yerr = subset[sd_col].to_numpy(dtype=float)
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            marker="o",
            markersize=4.8,
            linewidth=1.8,
            elinewidth=1.0,
            capsize=3,
            color=MODEL_COLORS[model_type],
            label=MODEL_LABELS[model_type],
        )
    for k, alpha in [(3, 0.14), (4, 0.08)]:
        ax.axvline(k, color="0.25", linestyle="--", linewidth=0.9, alpha=alpha * 4)
    ax.set_xticks(K_ORDER)
    ax.set_xlabel("Number of components/factors (k)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    style_axis(ax)


def plot_stability_panel(ax: plt.Axes, stability: pd.DataFrame) -> None:
    k_values = stability["n_factors"].astype(int).to_numpy()
    x = np.arange(len(k_values))
    width = 0.34
    split_mean = stability["mean_split_half_congruence"].to_numpy(dtype=float)
    split_sd = stability["sd_split_half_congruence"].to_numpy(dtype=float)
    boot_mean = stability["mean_bootstrap_congruence"].to_numpy(dtype=float)
    boot_sd = stability["sd_bootstrap_congruence"].to_numpy(dtype=float)

    ax.bar(
        x - width / 2,
        split_mean,
        width,
        yerr=split_sd,
        capsize=3,
        color=STABILITY_COLORS["split_half"],
        label="Split-half",
    )
    ax.bar(
        x + width / 2,
        boot_mean,
        width,
        yerr=boot_sd,
        capsize=3,
        color=STABILITY_COLORS["bootstrap"],
        label="Bootstrap",
    )
    ax.axhline(0.85, color="0.25", linestyle="--", linewidth=1.0, label="Stable threshold")
    ax.axhline(0.75, color="0.45", linestyle=":", linewidth=1.0, label="Moderate threshold")
    ax.set_ylim(0.70, 1.01)
    ax.set_xticks(x, [f"k={value}" for value in k_values])
    ax.set_xlabel("FA solution", fontsize=10)
    ax.set_ylabel("Factor congruence", fontsize=10)
    ax.set_title("C. Stability comparison", fontsize=11, fontweight="bold", loc="left")
    style_axis(ax)

    for xpos, values, errors in [
        (x - width / 2, split_mean, split_sd),
        (x + width / 2, boot_mean, boot_sd),
    ]:
        for xi, yi, err in zip(xpos, values, errors):
            ax.text(xi, yi + err + 0.006, f"{yi:.2f}", ha="center", va="bottom", fontsize=8)


def write_values(selection: pd.DataFrame, stability: pd.DataFrame, path: Path) -> None:
    rows: list[dict[str, object]] = []
    for _, row in selection.iterrows():
        rows.append(
            {
                "panel": "cv",
                "model_type": row["model_type"],
                "model_label": row["model_label"],
                "n_factors": int(row["n_factors"]),
                "metric": "cv_r2",
                "mean": row["cv_r2_mean"],
                "sd": row["cv_r2_sd"],
                "n_failed_folds": row["n_failed_folds"],
                "stability_flag": "",
            }
        )
        rows.append(
            {
                "panel": "cv",
                "model_type": row["model_type"],
                "model_label": row["model_label"],
                "n_factors": int(row["n_factors"]),
                "metric": "cv_mse",
                "mean": row["cv_mse_mean"],
                "sd": row["cv_mse_sd"],
                "n_failed_folds": row["n_failed_folds"],
                "stability_flag": "",
            }
        )
    for _, row in stability.iterrows():
        rows.append(
            {
                "panel": "stability",
                "model_type": row["model_type"],
                "model_label": "FA",
                "n_factors": int(row["n_factors"]),
                "metric": "split_half_congruence",
                "mean": row["mean_split_half_congruence"],
                "sd": row["sd_split_half_congruence"],
                "n_failed_folds": "",
                "stability_flag": row["suggested_stability_flag"],
            }
        )
        rows.append(
            {
                "panel": "stability",
                "model_type": row["model_type"],
                "model_label": "FA",
                "n_factors": int(row["n_factors"]),
                "metric": "bootstrap_congruence",
                "mean": row["mean_bootstrap_congruence"],
                "sd": row["sd_bootstrap_congruence"],
                "n_failed_folds": "",
                "stability_flag": row["suggested_stability_flag"],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    selection = load_selection(args.selection_csv)
    stability = load_stability(args.stability_csv)

    if stability.empty:
        raise SystemExit("ERROR: no FA k=3/k=4 stability rows found.")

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
    plot_cv_panel(
        axes[0],
        selection,
        "cv_r2_mean",
        "cv_r2_sd",
        "CV reconstruction R$^2$",
        "A. Cross-validated R$^2$",
    )
    plot_cv_panel(
        axes[1],
        selection,
        "cv_mse_mean",
        "cv_mse_sd",
        "CV reconstruction MSE",
        "B. Cross-validated MSE",
    )
    plot_stability_panel(axes[2], stability)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, frameon=False, fontsize=9, loc="lower right")
    axes[2].legend(frameon=False, fontsize=8, loc="lower left")

    fig.suptitle(
        "Model Selection and Stability for Latent Component Solutions",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )

    for path in [args.out_png, args.out_pdf]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    write_values(selection, stability, args.out_values)

    print(f"Wrote {args.out_png}")
    print(f"Wrote {args.out_pdf}")
    print(f"Wrote {args.out_values}")


if __name__ == "__main__":
    main()
