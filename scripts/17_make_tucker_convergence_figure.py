#!/usr/bin/env python3
"""Create Tucker convergence diagnostics for the final secondary models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from tensorly.decomposition import tucker
except ModuleNotFoundError as exc:  # pragma: no cover - only hit on missing envs.
    raise SystemExit("ERROR: tensorly is required for Tucker convergence diagnostics.") from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TENSOR_DIR = PROJECT_ROOT / "data" / "derivatives" / "tucker"
DEFAULT_MODEL_SELECTION = (
    PROJECT_ROOT / "results" / "tables" / "tucker_model_selection_tucker_secondary_convergent_final.csv"
)
DEFAULT_RANK_RECOMMENDATION = (
    PROJECT_ROOT / "results" / "tables" / "tucker_rank_recommendation_tucker_secondary_convergent_final.csv"
)
DEFAULT_OUT_PNG = PROJECT_ROOT / "results" / "figures" / "tucker_convergence_diagnostics.png"
DEFAULT_OUT_PDF = PROJECT_ROOT / "results" / "figures" / "tucker_convergence_diagnostics.pdf"
DEFAULT_OUT_VALUES = PROJECT_ROOT / "results" / "tables" / "tucker_convergence_diagnostics_values.csv"


TENSOR_ORDER = ["load", "validity", "polarity"]
TENSOR_LABELS = {
    "load": "Load",
    "validity": "Validity",
    "polarity": "Polarity",
}
TENSOR_COLORS = {
    "load": "#2f6f9f",
    "validity": "#3f7f5f",
    "polarity": "#b45f3c",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute TensorLy Tucker convergence traces for the final selected "
            "rank per tensor type and plot convergence plus rank-grid diagnostics."
        )
    )
    parser.add_argument("--tensor-dir", type=Path, default=DEFAULT_TENSOR_DIR)
    parser.add_argument("--model-selection", type=Path, default=DEFAULT_MODEL_SELECTION)
    parser.add_argument("--rank-recommendation", type=Path, default=DEFAULT_RANK_RECOMMENDATION)
    parser.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    parser.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    parser.add_argument("--out-values", type=Path, default=DEFAULT_OUT_VALUES)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    return parser.parse_args()


def require_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise SystemExit(f"ERROR: {path} missing required columns: {missing}")


def rank_tuple(row: pd.Series) -> tuple[int, int, int, int]:
    return (
        int(row["subject_rank"]),
        int(row["task_rank"]),
        int(row["condition_rank"]),
        int(row["roi_rank"]),
    )


def rank_sum(rank: tuple[int, int, int, int]) -> int:
    return int(sum(rank))


def load_inputs(
    model_selection_path: Path,
    rank_recommendation_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_selection = pd.read_csv(model_selection_path)
    rank_recommendation = pd.read_csv(rank_recommendation_path)
    require_columns(
        model_selection,
        [
            "tensor_type",
            "rank_string",
            "subject_rank",
            "task_rank",
            "condition_rank",
            "roi_rank",
            "reconstruction_mse",
            "reconstruction_r2",
            "relative_reconstruction_error",
            "n_parameters",
            "best_init_id",
        ],
        model_selection_path,
    )
    require_columns(
        rank_recommendation,
        [
            "tensor_type",
            "recommended_rank_string",
            "reconstruction_r2",
            "relative_reconstruction_error",
            "n_parameters",
        ],
        rank_recommendation_path,
    )
    model_selection = model_selection[model_selection["tensor_type"].isin(TENSOR_ORDER)].copy()
    rank_recommendation = rank_recommendation[rank_recommendation["tensor_type"].isin(TENSOR_ORDER)].copy()
    return model_selection, rank_recommendation


def selected_rows(model_selection: pd.DataFrame, recommendation: pd.DataFrame) -> pd.DataFrame:
    selected = model_selection.merge(
        recommendation.loc[:, ["tensor_type", "recommended_rank_string"]],
        left_on=["tensor_type", "rank_string"],
        right_on=["tensor_type", "recommended_rank_string"],
        how="inner",
    ).copy()
    if selected.empty:
        raise SystemExit("ERROR: no model-selection rows matched recommended Tucker ranks.")
    selected["tensor_type"] = pd.Categorical(selected["tensor_type"], categories=TENSOR_ORDER, ordered=True)
    return selected.sort_values("tensor_type").reset_index(drop=True)


def recompute_convergence(
    tensor_dir: Path,
    selected: pd.DataFrame,
    random_state: int,
    max_iter: int,
    tol: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trace_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for _, row in selected.iterrows():
        tensor_type = str(row["tensor_type"])
        tensor_path = tensor_dir / f"tensor_{tensor_type}_tucker_secondary_convergent_final.npy"
        if not tensor_path.is_file():
            raise SystemExit(f"ERROR: tensor file not found: {tensor_path}")
        tensor = np.load(tensor_path)
        rank = rank_tuple(row)
        best_init_id = int(row["best_init_id"])
        seed = random_state + 10_000 * best_init_id + rank_sum(rank)

        solution, errors = tucker(
            tensor,
            rank=rank,
            init="random",
            random_state=seed,
            n_iter_max=max_iter,
            tol=tol,
            return_errors=True,
        )
        errors = [float(value) for value in errors]
        for iteration, error in enumerate(errors, start=1):
            trace_rows.append(
                {
                    "panel": "convergence_trace",
                    "tensor_type": tensor_type,
                    "tensor_label": TENSOR_LABELS[tensor_type],
                    "rank_string": row["rank_string"],
                    "rank": ",".join(str(value) for value in rank),
                    "best_init_id": best_init_id,
                    "random_seed": seed,
                    "iteration": iteration,
                    "relative_reconstruction_error": error,
                    "reconstruction_r2": "",
                    "reconstruction_mse": "",
                    "n_parameters": row["n_parameters"],
                    "converged_before_max_iter": "",
                    "final_delta": "",
                }
            )

        final_delta = abs(errors[-2] - errors[-1]) if len(errors) >= 2 else np.nan
        converged = len(errors) < max_iter and (not np.isfinite(final_delta) or final_delta <= tol)
        # The solution object is intentionally not used further; the reported
        # model-selection metrics below come from the saved final analysis table.
        _ = solution
        summary_rows.append(
            {
                "panel": "selected_rank_summary",
                "tensor_type": tensor_type,
                "tensor_label": TENSOR_LABELS[tensor_type],
                "rank_string": row["rank_string"],
                "rank": ",".join(str(value) for value in rank),
                "best_init_id": best_init_id,
                "random_seed": seed,
                "iteration": len(errors),
                "relative_reconstruction_error": errors[-1] if errors else np.nan,
                "reconstruction_r2": row["reconstruction_r2"],
                "reconstruction_mse": row["reconstruction_mse"],
                "n_parameters": row["n_parameters"],
                "converged_before_max_iter": bool(converged),
                "final_delta": final_delta,
            }
        )

    return pd.DataFrame(trace_rows), pd.DataFrame(summary_rows)


def grid_values(model_selection: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    selected_keys = set(zip(selected["tensor_type"].astype(str), selected["rank_string"].astype(str)))
    rows: list[dict[str, Any]] = []
    for _, row in model_selection.iterrows():
        tensor_type = str(row["tensor_type"])
        key = (tensor_type, str(row["rank_string"]))
        rows.append(
            {
                "panel": "rank_grid",
                "tensor_type": tensor_type,
                "tensor_label": TENSOR_LABELS.get(tensor_type, tensor_type),
                "rank_string": row["rank_string"],
                "rank": ",".join(str(value) for value in rank_tuple(row)),
                "best_init_id": row["best_init_id"],
                "random_seed": "",
                "iteration": "",
                "relative_reconstruction_error": row["relative_reconstruction_error"],
                "reconstruction_r2": row["reconstruction_r2"],
                "reconstruction_mse": row["reconstruction_mse"],
                "n_parameters": row["n_parameters"],
                "converged_before_max_iter": "",
                "final_delta": "",
                "recommended_rank": key in selected_keys,
            }
        )
    return pd.DataFrame(rows)


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color="0.88", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9)


def plot_convergence(ax: plt.Axes, traces: pd.DataFrame) -> None:
    for tensor_type in TENSOR_ORDER:
        subset = traces[traces["tensor_type"].eq(tensor_type)].copy()
        if subset.empty:
            continue
        ax.plot(
            subset["iteration"],
            subset["relative_reconstruction_error"],
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=TENSOR_COLORS[tensor_type],
            label=TENSOR_LABELS[tensor_type],
        )
    ax.set_xlabel("HALS iteration", fontsize=10)
    ax.set_ylabel("Relative reconstruction error", fontsize=10)
    ax.set_title("A. Tucker optimization convergence", fontsize=11, fontweight="bold", loc="left")
    style_axis(ax)
    ax.legend(frameon=False, fontsize=9)


def plot_summary(ax: plt.Axes, summary: pd.DataFrame) -> None:
    summary = summary.copy()
    summary["tensor_type"] = pd.Categorical(summary["tensor_type"], categories=TENSOR_ORDER, ordered=True)
    summary = summary.sort_values("tensor_type")
    x = np.arange(len(summary))
    colors = [TENSOR_COLORS[str(tensor)] for tensor in summary["tensor_type"]]
    values = pd.to_numeric(summary["reconstruction_r2"], errors="coerce").to_numpy(dtype=float)
    ax.bar(x, values, color=colors, width=0.58)
    ax.set_xticks(x, summary["tensor_label"])
    ax.set_ylim(0, max(0.80, float(np.nanmax(values)) * 1.18))
    ax.set_ylabel("Reconstruction R$^2$", fontsize=10)
    ax.set_title("B. Final selected-rank fit", fontsize=11, fontweight="bold", loc="left")
    for xpos, value, row in zip(x, values, summary.to_dict("records")):
        label = f"R$^2$={value:.3f}\nerr={float(row['relative_reconstruction_error']):.3f}\niter={int(row['iteration'])}"
        ax.text(xpos, value + 0.025, label, ha="center", va="bottom", fontsize=8)
    style_axis(ax)


def plot_rank_grid(ax: plt.Axes, grid: pd.DataFrame, selected: pd.DataFrame) -> None:
    for tensor_type in TENSOR_ORDER:
        subset = grid[grid["tensor_type"].eq(tensor_type)].copy()
        if subset.empty:
            continue
        subset = subset.sort_values("n_parameters")
        ax.plot(
            subset["n_parameters"],
            subset["reconstruction_r2"],
            marker="o",
            markersize=4,
            linewidth=1.6,
            color=TENSOR_COLORS[tensor_type],
            label=TENSOR_LABELS[tensor_type],
        )
        chosen = selected[selected["tensor_type"].astype(str).eq(tensor_type)]
        if not chosen.empty:
            ax.scatter(
                chosen["n_parameters"],
                chosen["reconstruction_r2"],
                s=90,
                facecolors="none",
                edgecolors=TENSOR_COLORS[tensor_type],
                linewidths=2.0,
                zorder=4,
            )
    ax.set_xlabel("Number of Tucker parameters", fontsize=10)
    ax.set_ylabel("Reconstruction R$^2$", fontsize=10)
    ax.set_title("C. Rank-grid fit quality", fontsize=11, fontweight="bold", loc="left")
    style_axis(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower right")


def write_values(
    traces: pd.DataFrame,
    summary: pd.DataFrame,
    grid: pd.DataFrame,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([traces, summary, grid], ignore_index=True).to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    model_selection, recommendation = load_inputs(args.model_selection, args.rank_recommendation)
    selected = selected_rows(model_selection, recommendation)
    traces, summary = recompute_convergence(
        args.tensor_dir,
        selected,
        args.random_state,
        args.max_iter,
        args.tol,
    )
    grid = grid_values(model_selection, selected)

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
    plot_convergence(axes[0], traces)
    plot_summary(axes[1], summary)
    plot_rank_grid(axes[2], grid, selected)
    fig.suptitle(
        "Tucker Decomposition Convergence Diagnostics",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    fig.text(
        0.01,
        -0.03,
        "Convergence traces were recomputed for the final recommended rank per tensor using the saved best_init_id seed. "
        "Rings in panel C mark the selected rank s4_t2_c2_r4.",
        fontsize=8.5,
        color="0.25",
    )

    for path in [args.out_png, args.out_pdf]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    write_values(traces, summary, grid, args.out_values)
    print(f"Wrote {args.out_png}")
    print(f"Wrote {args.out_pdf}")
    print(f"Wrote {args.out_values}")


if __name__ == "__main__":
    main()
