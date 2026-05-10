#!/usr/bin/env python3
"""Extract ROI-level values from trial-wise LSS beta maps.

The default atlas is Schaefer 2018 with 100 parcels, 7 networks, and 2 mm
resolution. Raw ROI means are preserved before optional standardization.

Examples
--------
python scripts/06_extract_roi_betas.py

python scripts/06_extract_roi_betas.py --max-runs 2 --dry-run

python scripts/06_extract_roi_betas.py \
    --atlas-img path/to/atlas.nii.gz \
    --atlas-labels path/to/labels.csv \
    --atlas-name custom100
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.datasets import fetch_atlas_schaefer_2018
from nilearn.maskers import NiftiLabelsMasker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BETA_INDEX = PROJECT_ROOT / "results" / "tables" / "beta_index.csv"
DEFAULT_BETA_DIR = PROJECT_ROOT / "results" / "trialwise_betas_lss"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "derivatives" / "roi_matrices"
DEFAULT_ATLAS_CACHE = PROJECT_ROOT / "data" / "derivatives" / "atlases"

DEFAULT_ATLAS_NAME = "schaefer100"
DEFAULT_SCHAEFER_N_ROIS = 100
DEFAULT_SCHAEFER_YEO_NETWORKS = 7
DEFAULT_SCHAEFER_RESOLUTION_MM = 2

USABLE_BETA_STATUSES = {"OK", "SKIPPED_EXISTING"}
STANDARDIZE_GROUP_COLUMNS = ("subject", "run")

INDEX_REQUIRED_COLUMNS = (
    "subject",
    "task",
    "run",
    "beta_volume_index",
    "status",
    "beta_file",
)

METADATA_COLUMNS = (
    "subject",
    "task",
    "run",
    "beta_volume_index",
    "beta_volume_number",
    "trial_index",
    "trial_id",
    "onset_conclusion",
    "duration",
    "trial_type_original",
    "trial_type_corrected",
    "trial_type",
    "load",
    "validity",
    "polarity",
    "accuracy",
    "response_time",
    "stim_file",
    "n_reasoning_trials",
    "n_control_trials",
    "n_scans",
    "t_r",
    "n_confounds",
    "status",
    "message",
    "beta_file",
    "bold_file",
    "events_source",
    "confounds_file",
    "mask_file",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract Schaefer100 ROI features from 4D trial-wise LSS beta maps "
            "and write aligned CSV/NPY matrices."
        )
    )
    parser.add_argument(
        "--beta-index",
        type=Path,
        default=DEFAULT_BETA_INDEX,
        help=f"beta_index.csv from 05_trialwise_beta_lss.py. Default: {DEFAULT_BETA_INDEX}",
    )
    parser.add_argument(
        "--beta-dir",
        type=Path,
        default=DEFAULT_BETA_DIR,
        help=(
            "Directory used to resolve relative or stale beta_file paths. "
            f"Default: {DEFAULT_BETA_DIR}"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory for ROI matrices. Default: {DEFAULT_OUT_DIR}",
    )
    parser.add_argument(
        "--atlas-name",
        default=DEFAULT_ATLAS_NAME,
        help=(
            "Suffix used in output filenames. Default: schaefer100. "
            "Use a different name with custom atlas inputs."
        ),
    )
    parser.add_argument(
        "--atlas-img",
        type=Path,
        default=None,
        help="Optional atlas label image. If omitted, fetch Schaefer 2018.",
    )
    parser.add_argument(
        "--atlas-labels",
        type=Path,
        default=None,
        help="Optional CSV/TSV/TXT labels for --atlas-img.",
    )
    parser.add_argument(
        "--atlas-cache-dir",
        type=Path,
        default=DEFAULT_ATLAS_CACHE,
        help=f"Cache directory for fetched Schaefer atlas. Default: {DEFAULT_ATLAS_CACHE}",
    )
    parser.add_argument(
        "--schaefer-n-rois",
        type=int,
        default=DEFAULT_SCHAEFER_N_ROIS,
        help="Number of Schaefer parcels to fetch. Default: 100.",
    )
    parser.add_argument(
        "--schaefer-yeo-networks",
        type=int,
        default=DEFAULT_SCHAEFER_YEO_NETWORKS,
        help="Number of Yeo networks for Schaefer labels. Default: 7.",
    )
    parser.add_argument(
        "--schaefer-resolution-mm",
        type=int,
        default=DEFAULT_SCHAEFER_RESOLUTION_MM,
        help="Schaefer atlas resolution in mm. Default: 2.",
    )
    parser.add_argument(
        "--include-status",
        nargs="+",
        default=sorted(USABLE_BETA_STATUSES),
        help="beta_index status values to include. Default: OK SKIPPED_EXISTING.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Extract only the first N unique beta files, useful for smoke tests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and planned extraction without writing outputs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing ROI matrix outputs. Existing files are preserved by default.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-run extraction messages.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def output_paths(out_dir: Path, atlas_name: str) -> dict[str, Path]:
    suffix = atlas_name.strip() or DEFAULT_ATLAS_NAME
    return {
        "wide_csv": out_dir / f"trialwise_roi_betas_{suffix}.csv",
        "raw_csv": out_dir / f"trialwise_roi_betas_{suffix}_raw.csv",
        "zscored_csv": out_dir / f"trialwise_roi_betas_{suffix}_zscored.csv",
        "matrix_npy": out_dir / f"X_{suffix}.npy",
        "metadata_csv": out_dir / f"metadata_{suffix}.csv",
        "labels_csv": out_dir / f"roi_labels_{suffix}.csv",
    }


def existing_outputs(paths: dict[str, Path]) -> list[Path]:
    return [path for path in paths.values() if path.exists()]


def read_beta_index(path: Path, include_status: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"ERROR: beta index not found: {path}")

    beta_index = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(set(INDEX_REQUIRED_COLUMNS) - set(beta_index.columns))
    if missing:
        raise SystemExit(
            "ERROR: beta index is missing required columns: " + ", ".join(missing)
        )

    beta_index["beta_volume_index"] = pd.to_numeric(
        beta_index["beta_volume_index"], errors="coerce"
    )
    beta_index = beta_index[beta_index["status"].isin(include_status)].copy()
    beta_index = beta_index[beta_index["beta_volume_index"].notna()].copy()
    beta_index["beta_volume_index"] = beta_index["beta_volume_index"].astype(int)
    beta_index["run"] = beta_index["run"].astype(str).str.zfill(2)
    return beta_index


def path_candidates(raw_path: str, beta_dir: Path) -> Iterable[Path]:
    if raw_path:
        path = Path(raw_path)
        if path.is_absolute():
            yield path
        else:
            yield PROJECT_ROOT / path
            yield beta_dir / path
        yield beta_dir / path.name


def resolve_beta_file(raw_path: str, beta_dir: Path) -> Path | None:
    for candidate in path_candidates(raw_path, beta_dir):
        if candidate.is_file():
            return candidate.resolve()
    return None


def add_resolved_beta_paths(beta_index: pd.DataFrame, beta_dir: Path) -> pd.DataFrame:
    prepared = beta_index.copy()
    prepared["resolved_beta_file"] = [
        str(path) if path is not None else ""
        for path in (
            resolve_beta_file(raw_path, beta_dir)
            for raw_path in prepared["beta_file"].astype(str)
        )
    ]
    missing = prepared["resolved_beta_file"].eq("")
    if missing.any():
        examples = prepared.loc[missing, "beta_file"].head(5).tolist()
        logging.warning(
            "Dropping %s beta_index rows with missing beta files. Examples: %s",
            int(missing.sum()),
            examples,
        )
        prepared = prepared[~missing].copy()
    return prepared


def get_bunch_value(bunch: object, key: str) -> object:
    if isinstance(bunch, dict):
        return bunch[key]
    return getattr(bunch, key)


def decode_label(label: object) -> str:
    if isinstance(label, bytes):
        return label.decode("utf-8")
    return str(label)


def fetch_default_atlas(args: argparse.Namespace) -> tuple[Path, list[str], list[int]]:
    cache_dir = resolve_path(args.atlas_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        atlas = fetch_atlas_schaefer_2018(
            n_rois=args.schaefer_n_rois,
            yeo_networks=args.schaefer_yeo_networks,
            resolution_mm=args.schaefer_resolution_mm,
            data_dir=str(cache_dir),
            verbose=0,
        )
    except Exception as exc:
        raise SystemExit(
            "ERROR: could not fetch Schaefer 2018 atlas with Nilearn. "
            "Provide --atlas-img and optionally --atlas-labels. "
            f"Original error: {exc}"
        ) from exc

    atlas_img = Path(str(get_bunch_value(atlas, "maps"))).resolve()
    labels = [decode_label(label) for label in get_bunch_value(atlas, "labels")]
    atlas_values = (
        list(range(0, len(labels)))
        if len(labels) == args.schaefer_n_rois + 1
        else list(range(1, len(labels) + 1))
    )
    return atlas_img, labels, atlas_values


def read_custom_labels(path: Path) -> tuple[list[str], list[int]]:
    labels_path = resolve_path(path)
    if not labels_path.is_file():
        raise SystemExit(f"ERROR: atlas labels file not found: {labels_path}")

    suffix = labels_path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        labels_frame = pd.read_csv(labels_path, sep=sep)
        if labels_frame.empty:
            return [], []

        label_column = next(
            (
                column
                for column in ["roi_label", "label", "name", "network", "region"]
                if column in labels_frame.columns
            ),
            labels_frame.columns[-1],
        )
        value_column = next(
            (
                column
                for column in ["atlas_value", "roi_index", "index", "id", "label_id"]
                if column in labels_frame.columns
            ),
            None,
        )

        labels = labels_frame[label_column].astype(str).tolist()
        if value_column is None:
            atlas_values = list(range(1, len(labels) + 1))
        else:
            atlas_values = (
                pd.to_numeric(labels_frame[value_column], errors="coerce")
                .fillna(pd.Series(range(1, len(labels) + 1)))
                .astype(int)
                .tolist()
            )
        return labels, atlas_values

    labels: list[str] = []
    atlas_values: list[int] = []
    with labels_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = [part.strip() for part in re_split_label_line(line)]
            if len(parts) >= 2 and parts[0].isdigit():
                atlas_values.append(int(parts[0]))
                labels.append(parts[1])
            else:
                atlas_values.append(line_number)
                labels.append(line)
    return labels, atlas_values


def re_split_label_line(line: str) -> list[str]:
    if "\t" in line:
        return line.split("\t", 1)
    if "," in line:
        return line.split(",", 1)
    return [line]


def load_atlas(args: argparse.Namespace) -> tuple[Path, list[str], list[int]]:
    if args.atlas_img is None:
        return fetch_default_atlas(args)

    atlas_img = resolve_path(args.atlas_img)
    if not atlas_img.is_file():
        raise SystemExit(f"ERROR: atlas image not found: {atlas_img}")

    if args.atlas_labels is None:
        logging.warning("No --atlas-labels provided; generic ROI labels will be used.")
        return atlas_img, [], []

    labels, atlas_values = read_custom_labels(args.atlas_labels)
    return atlas_img, labels, atlas_values


def make_masker(atlas_img: Path) -> NiftiLabelsMasker:
    return NiftiLabelsMasker(
        labels_img=str(atlas_img),
        strategy="mean",
        standardize=False,
        resampling_target="data",
        keep_masked_labels=False,
        verbose=0,
    )


def adjust_roi_labels(
    labels: list[str],
    atlas_values: list[int],
    n_rois: int,
) -> pd.DataFrame:
    adjusted_labels = labels.copy()
    adjusted_values = atlas_values.copy()

    if len(adjusted_labels) == n_rois + 1:
        adjusted_labels = adjusted_labels[1:]
        if len(adjusted_values) == n_rois + 1:
            if adjusted_values[0] == 0:
                adjusted_values = adjusted_values[1:]
            elif adjusted_values[0] == 1 and adjusted_values[-1] == n_rois + 1:
                adjusted_values = list(range(1, n_rois + 1))
            else:
                adjusted_values = adjusted_values[1:]

    if len(adjusted_labels) < n_rois:
        start = len(adjusted_labels) + 1
        adjusted_labels.extend(f"ROI_{roi_index:03d}" for roi_index in range(start, n_rois + 1))

    if len(adjusted_values) == n_rois + 1:
        adjusted_values = adjusted_values[1:]
    if len(adjusted_values) < n_rois:
        start = len(adjusted_values) + 1
        adjusted_values.extend(range(start, n_rois + 1))

    adjusted_labels = adjusted_labels[:n_rois]
    adjusted_values = adjusted_values[:n_rois]

    return pd.DataFrame(
        {
            "roi_index": range(1, n_rois + 1),
            "atlas_value": adjusted_values,
            "roi_label": adjusted_labels,
            "column": [f"roi_{roi_index:03d}" for roi_index in range(1, n_rois + 1)],
        }
    )


def complete_metadata_columns(frame: pd.DataFrame) -> pd.DataFrame:
    metadata = frame.copy()
    for column in METADATA_COLUMNS:
        if column not in metadata.columns:
            metadata[column] = ""
    return metadata.loc[:, METADATA_COLUMNS]


def extract_group(
    *,
    beta_file: Path,
    group: pd.DataFrame,
    masker: NiftiLabelsMasker,
) -> tuple[pd.DataFrame, np.ndarray]:
    image = nib.load(str(beta_file))
    if len(image.shape) != 4:
        raise ValueError(f"Beta image is not 4D: {beta_file}")

    n_volumes = int(image.shape[3])
    group_sorted = group.sort_values("beta_volume_index", kind="stable").copy()
    expected_volumes = len(group_sorted)
    if n_volumes != expected_volumes:
        raise ValueError(
            f"{beta_file} has {n_volumes} volumes, but beta_index has "
            f"{expected_volumes} rows"
        )

    expected_indices = list(range(n_volumes))
    observed_indices = group_sorted["beta_volume_index"].astype(int).tolist()
    if observed_indices != expected_indices:
        raise ValueError(
            f"{beta_file} beta_volume_index values are not 0..{n_volumes - 1}: "
            f"{observed_indices[:10]}"
        )

    roi_values = masker.fit_transform(str(beta_file))
    if roi_values.shape[0] != n_volumes:
        raise ValueError(
            f"Masker returned {roi_values.shape[0]} rows for {beta_file}, "
            f"expected {n_volumes}"
        )

    metadata = complete_metadata_columns(group_sorted)
    return metadata, np.asarray(roi_values, dtype=float)


def standardize_within_runs(
    metadata: pd.DataFrame,
    roi_values: np.ndarray,
) -> np.ndarray:
    standardized = np.zeros_like(roi_values, dtype=float)
    group_keys = metadata.loc[:, list(STANDARDIZE_GROUP_COLUMNS)].astype(str)
    grouped = group_keys.groupby(list(STANDARDIZE_GROUP_COLUMNS), sort=False).groups

    for row_indices in grouped.values():
        positions = np.asarray(list(row_indices), dtype=int)
        values = roi_values[positions, :]
        means = np.nanmean(values, axis=0)
        stds = np.nanstd(values, axis=0, ddof=0)
        stds = np.where(np.isfinite(stds) & (stds > 0), stds, 1.0)
        centered = (values - means) / stds
        standardized[positions, :] = np.nan_to_num(centered, nan=0.0, posinf=0.0, neginf=0.0)

    return standardized


def write_outputs(
    *,
    metadata: pd.DataFrame,
    roi_raw: np.ndarray,
    roi_zscored: np.ndarray,
    roi_labels: pd.DataFrame,
    paths: dict[str, Path],
) -> None:
    paths["wide_csv"].parent.mkdir(parents=True, exist_ok=True)

    roi_columns = roi_labels["column"].tolist()
    raw_frame = pd.DataFrame(roi_raw, columns=roi_columns)
    zscored_frame = pd.DataFrame(roi_zscored, columns=roi_columns)
    raw_wide = pd.concat([metadata.reset_index(drop=True), raw_frame], axis=1)
    zscored_wide = pd.concat([metadata.reset_index(drop=True), zscored_frame], axis=1)

    zscored_wide.to_csv(paths["wide_csv"], index=False)
    raw_wide.to_csv(paths["raw_csv"], index=False)
    zscored_wide.to_csv(paths["zscored_csv"], index=False)
    np.save(paths["matrix_npy"], roi_zscored)
    metadata.to_csv(paths["metadata_csv"], index=False)
    roi_labels.to_csv(paths["labels_csv"], index=False)


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    beta_index_path = resolve_path(args.beta_index)
    beta_dir = resolve_path(args.beta_dir)
    out_dir = resolve_path(args.out_dir)
    include_status = set(args.include_status)
    paths = output_paths(out_dir, args.atlas_name)

    beta_index = read_beta_index(beta_index_path, include_status)
    beta_index = add_resolved_beta_paths(beta_index, beta_dir)
    if beta_index.empty:
        raise SystemExit("ERROR: no usable beta_index rows with existing beta files.")

    unique_beta_files = beta_index["resolved_beta_file"].drop_duplicates().tolist()
    if args.max_runs is not None:
        unique_beta_files = unique_beta_files[: args.max_runs]
        beta_index = beta_index[beta_index["resolved_beta_file"].isin(unique_beta_files)].copy()

    if args.dry_run:
        print(f"Would extract {len(beta_index)} beta volumes from {len(unique_beta_files)} beta files")
        print(f"Would write outputs to {out_dir}")
        return 0

    existing = existing_outputs(paths)
    if existing and not args.overwrite:
        existing_text = "\n".join(str(path) for path in existing)
        raise SystemExit(
            "ERROR: ROI matrix outputs already exist and --overwrite was not passed. "
            "Existing files are preserved by default.\n"
            + existing_text
        )

    atlas_img, labels, atlas_values = load_atlas(args)
    masker = make_masker(atlas_img)

    metadata_frames: list[pd.DataFrame] = []
    roi_arrays: list[np.ndarray] = []
    failed_files: list[str] = []

    for beta_file_string, group in beta_index.groupby("resolved_beta_file", sort=False):
        beta_file = Path(beta_file_string)
        logging.info("Extracting %s", beta_file)
        try:
            metadata, roi_values = extract_group(
                beta_file=beta_file,
                group=group,
                masker=masker,
            )
        except Exception as exc:
            logging.warning("Skipping %s: %s", beta_file, exc)
            failed_files.append(f"{beta_file}: {exc}")
            continue

        metadata_frames.append(metadata)
        roi_arrays.append(roi_values)

    if not roi_arrays:
        raise SystemExit("ERROR: ROI extraction failed for all beta files.")

    metadata_all = pd.concat(metadata_frames, ignore_index=True)
    roi_raw = np.vstack(roi_arrays)
    roi_standardized = standardize_within_runs(metadata_all, roi_raw)
    roi_labels = adjust_roi_labels(labels, atlas_values, roi_raw.shape[1])

    write_outputs(
        metadata=metadata_all,
        roi_raw=roi_raw,
        roi_zscored=roi_standardized,
        roi_labels=roi_labels,
        paths=paths,
    )

    print(f"Read beta index rows from {beta_index_path}")
    print(f"Extracted {roi_raw.shape[0]} beta volumes x {roi_raw.shape[1]} ROIs")
    print("WARNING: trialwise_roi_betas_schaefer100.csv is the z-scored compatibility matrix.")
    print("WARNING: use *_raw.csv for raw ROI means from future extractions.")
    print(f"Wrote raw ROI CSV to {paths['raw_csv']}")
    print(f"Wrote z-scored ROI CSV to {paths['zscored_csv']}")
    print(f"Wrote compatibility ROI CSV to {paths['wide_csv']}")
    print(f"Wrote z-scored X matrix to {paths['matrix_npy']}")
    print(f"Wrote metadata to {paths['metadata_csv']}")
    print(f"Wrote ROI labels to {paths['labels_csv']}")
    if failed_files:
        print(f"Skipped {len(failed_files)} beta files with extraction errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
