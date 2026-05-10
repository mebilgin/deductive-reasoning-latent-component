"""Reusable ROI column, standardization, and CV split utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


ROI_COLUMN_RE = re.compile(r"^roi_\d{3}$")


@dataclass(frozen=True)
class Fold:
    """One cross-validation fold with explicit train/test row positions."""

    label: str
    train_idx: np.ndarray
    test_idx: np.ndarray


def get_roi_columns(df: pd.DataFrame) -> list[str]:
    """Return ROI columns named roi_XXX, sorted by numeric ROI index."""

    roi_columns = [column for column in df.columns if ROI_COLUMN_RE.match(str(column))]
    return sorted(roi_columns, key=lambda column: int(str(column).split("_")[1]))


def fit_scaler_train_only(X_train: np.ndarray, method: str = "zscore") -> dict[str, np.ndarray | str]:
    """Fit a scaler on training data only.

    Parameters
    ----------
    X_train
        Training samples by features.
    method
        Currently supports ``"zscore"`` and ``"none"``.
    """

    method = method.lower()
    if method == "none":
        return {"method": "none"}
    if method != "zscore":
        raise ValueError(f"Unsupported scaler method: {method}")

    X_train = np.asarray(X_train, dtype=float)
    mean = np.nanmean(X_train, axis=0)
    scale = np.nanstd(X_train, axis=0, ddof=0)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return {"method": "zscore", "mean": mean, "scale": scale}


def apply_scaler(X: np.ndarray, scaler: dict[str, np.ndarray | str]) -> np.ndarray:
    """Apply a scaler returned by :func:`fit_scaler_train_only`."""

    X = np.asarray(X, dtype=float)
    method = str(scaler.get("method", "none")).lower()
    if method == "none":
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if method != "zscore":
        raise ValueError(f"Unsupported scaler method: {method}")

    transformed = (X - scaler["mean"]) / scaler["scale"]
    return np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)


def standardize_within_groups(
    df: pd.DataFrame,
    roi_cols: list[str],
    group_cols: list[str],
) -> pd.DataFrame:
    """Z-score ROI columns within metadata groups.

    This function is useful for sensitivity analyses and plotting. For final
    cross-validation, prefer fold-specific use so held-out data are not used to
    estimate training-fold scalers.
    """

    if not roi_cols:
        raise ValueError("No ROI columns were provided.")
    if not group_cols:
        raise ValueError("No group columns were provided.")

    standardized = df.copy()
    for _, idx in standardized.groupby(group_cols, sort=False).groups.items():
        values = standardized.loc[idx, roi_cols].to_numpy(dtype=float)
        mean = np.nanmean(values, axis=0)
        scale = np.nanstd(values, axis=0, ddof=0)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        centered = (values - mean) / scale
        standardized.loc[idx, roi_cols] = np.nan_to_num(
            centered,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    return standardized


def make_cv_splits(metadata: pd.DataFrame, split_type: str) -> list[Fold]:
    """Create leave-group-out CV splits from metadata.

    Supported ``split_type`` values are ``leave_run_out``,
    ``leave_subject_out``, and ``leave_task_out``. ``leave_run_out`` treats a
    subject/task/run acquisition as the held-out unit.
    """

    split_type = split_type.lower()
    if split_type == "leave_run_out":
        required = ["subject", "task", "run"]
        labels = metadata.loc[:, required].astype(str).agg("::".join, axis=1)
    elif split_type == "leave_subject_out":
        required = ["subject"]
        labels = metadata["subject"].astype(str)
    elif split_type == "leave_task_out":
        required = ["task"]
        labels = metadata["task"].astype(str)
    else:
        raise ValueError(f"Unsupported split_type: {split_type}")

    missing = [column for column in required if column not in metadata.columns]
    if missing:
        raise ValueError(f"Metadata missing columns for {split_type}: {missing}")

    all_indices = np.arange(len(metadata))
    folds: list[Fold] = []
    for label in pd.Series(labels).drop_duplicates().tolist():
        test_idx = np.flatnonzero(labels.to_numpy() == label)
        train_idx = np.setdiff1d(all_indices, test_idx, assume_unique=True)
        folds.append(Fold(label=str(label), train_idx=train_idx, test_idx=test_idx))
    return folds
