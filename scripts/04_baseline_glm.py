#!/usr/bin/env python3
"""Run simple first-level sanity-check GLMs with Nilearn.

This is intentionally lightweight. It models conclusion-locked reasoning
events against the implicit baseline/null periods, then optionally fits a
2-premise vs 3-premise load contrast when both event types are present.

Examples
--------
python scripts/04_baseline_glm.py

python scripts/04_baseline_glm.py --dry-run --max-runs 4
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import nibabel as nib
import pandas as pd
from nilearn.glm.first_level import FirstLevelModel
from nilearn.glm.second_level import SecondLevelModel
from nilearn.image import mean_img


PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_FMRIPREP_ROOT = (
    Path.home() / "OneDrive" / "Desktop" / "p-noroimaging" / "derivatives"
)
REPO_FMRIPREP_ROOT = PROJECT_ROOT / "data" / "fmriprep"
DEFAULT_EVENTS_CSV = (
    PROJECT_ROOT / "data" / "derivatives" / "events_clean" / "all_events_clean.csv"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "first_level_glm"
DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "results" / "tables" / "baseline_glm_summary.csv"

BOLD_PATTERN = "*desc-preproc_bold.nii.gz"
CONFOUNDS_PATTERN = "*confounds_timeseries.tsv"
DEFAULT_SPACE = "MNI152NLin2009cAsym"
BIDS_ENTITY_RE = re.compile(r"(?:^|_)(?P<key>[A-Za-z0-9]+)-(?P<value>[^_]+)")
LOAD_RE = re.compile(r"^(?P<load>[23])(?:_|$)")

MISSING_VALUE_STRINGS = ("n/a", "N/A", "na", "NA", "nan", "NaN", "")
CONTROL_LABELS = {"control", "null", "baseline", "rest"}

MOTION_BASE_COLUMNS = (
    "trans_x",
    "trans_y",
    "trans_z",
    "rot_x",
    "rot_y",
    "rot_z",
)
EXTRA_CONFOUND_COLUMNS = ("framewise_displacement",)

SUMMARY_COLUMNS = (
    "level",
    "subject",
    "task",
    "run",
    "model",
    "contrast",
    "status",
    "n_scans",
    "t_r",
    "n_events",
    "n_2_premise",
    "n_3_premise",
    "n_confounds",
    "n_input_maps",
    "n_subject_maps",
    "bold_file",
    "events_source",
    "confounds_file",
    "mask_file",
    "effect_map",
    "z_map",
    "stat_map",
    "message",
)


@dataclass(frozen=True)
class RunKey:
    subject: str
    task: str
    run: str


@dataclass(frozen=True)
class EventBundle:
    events: pd.DataFrame
    source: str


def default_fmriprep_root() -> Path:
    if USER_FMRIPREP_ROOT.is_dir():
        return USER_FMRIPREP_ROOT
    return REPO_FMRIPREP_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit simple sanity-check GLMs from fMRIPrep preprocessed BOLD files, "
            "confounds, and cleaned conclusion-locked events."
        )
    )
    parser.add_argument(
        "--fmriprep-root",
        type=Path,
        default=default_fmriprep_root(),
        help=f"fMRIPrep derivatives root. Default: {default_fmriprep_root()}",
    )
    parser.add_argument(
        "--events-csv",
        type=Path,
        default=DEFAULT_EVENTS_CSV,
        help=(
            "Clean long-format events CSV from 02_clean_events.py. "
            f"Default: {DEFAULT_EVENTS_CSV}"
        ),
    )
    parser.add_argument(
        "--events-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory of per-run *_events_conclusion_locked.tsv files. "
            "If the events CSV is empty, the script falls back to "
            "<fmriprep-root>/events_conclusion_locked when present."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory for first- and group-level NIfTI outputs. Default: {DEFAULT_OUT_DIR}",
    )
    parser.add_argument(
        "--out-summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help=f"Summary CSV path. Default: {DEFAULT_SUMMARY_CSV}",
    )
    parser.add_argument(
        "--space",
        default=DEFAULT_SPACE,
        help=f"Template space to prefer for BOLD and masks. Default: {DEFAULT_SPACE}",
    )
    parser.add_argument(
        "--t-r",
        type=float,
        default=None,
        help="Override repetition time in seconds. By default, infer from JSON/header.",
    )
    parser.add_argument(
        "--smoothing-fwhm",
        type=float,
        default=5.0,
        help="First-level smoothing FWHM in mm. Use 0 for no smoothing. Default: 5.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of jobs passed to Nilearn first-level models. Default: 1.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Process only the first N BOLD runs, useful for smoke tests.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not refit a contrast when its output maps already exist.",
    )
    parser.add_argument(
        "--no-group-level",
        action="store_true",
        help="Skip simple second-level one-sample maps.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check run/event/confound matching and write summary rows without fitting GLMs.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-run progress messages.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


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


def parse_bids_entities(path: Path) -> dict[str, str]:
    name = path.name
    for suffix in (
        ".nii.gz",
        ".tsv",
        ".json",
        "_events_conclusion_locked",
        "_desc-confounds_timeseries",
    ):
        if name.endswith(suffix):
            name = name[: -len(suffix)]

    return {
        match.group("key").lower(): match.group("value")
        for match in BIDS_ENTITY_RE.finditer(name)
    }


def key_from_path(path: Path) -> RunKey:
    entities = parse_bids_entities(path)
    if "sub" not in entities:
        for part in path.parts:
            if part.lower().startswith("sub-"):
                entities["sub"] = part.split("-", 1)[1]
                break
    return RunKey(
        subject=canonical_subject(entities.get("sub")),
        task=canonical_task(entities.get("task")),
        run=canonical_run(entities.get("run")),
    )


def normalize_key(subject: object, task: object, run: object) -> RunKey:
    subject_value = None if pd.isna(subject) else str(subject)
    task_value = None if pd.isna(task) else str(task)
    run_value = None if pd.isna(run) else str(run)
    return RunKey(
        subject=canonical_subject(subject_value),
        task=canonical_task(task_value),
        run=canonical_run(run_value),
    )


def safe_name(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")
    return clean or "unnamed"


def find_bold_files(fmriprep_root: Path, space: str) -> list[Path]:
    bold_files = sorted(path for path in fmriprep_root.rglob(BOLD_PATTERN) if path.is_file())
    preferred = [path for path in bold_files if f"space-{space}" in path.name]
    return preferred or bold_files


def index_by_run(paths: list[Path]) -> dict[RunKey, Path]:
    indexed: dict[RunKey, Path] = {}
    for path in paths:
        key = key_from_path(path)
        if key in indexed:
            logging.warning("Duplicate file for %s; keeping first: %s", key, indexed[key])
            continue
        indexed[key] = path
    return indexed


def find_mask_for_bold(bold_path: Path, space: str) -> Path | None:
    direct = Path(str(bold_path).replace("_desc-preproc_bold.nii.gz", "_desc-brain_mask.nii.gz"))
    if direct.is_file():
        return direct

    key = key_from_path(bold_path)
    pattern = (
        f"{key.subject}_task-{key.task}_run-{key.run}_space-{space}"
        "*desc-brain_mask.nii.gz"
    )
    matches = sorted(path for path in bold_path.parent.glob(pattern) if path.is_file())
    if matches:
        return matches[0]
    return None


def infer_t_r(bold_path: Path, override: float | None) -> float:
    if override is not None:
        return override

    json_path = Path(str(bold_path).replace(".nii.gz", ".json"))
    if json_path.is_file():
        try:
            with json_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            repetition_time = metadata.get("RepetitionTime")
            if repetition_time:
                return float(repetition_time)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logging.warning("Could not read RepetitionTime from %s: %s", json_path, exc)

    img = nib.load(str(bold_path))
    zooms = img.header.get_zooms()
    if len(zooms) >= 4 and zooms[3]:
        return float(zooms[3])
    raise ValueError(f"Could not infer TR for {bold_path}")


def n_scans_for_bold(bold_path: Path) -> int:
    shape = nib.load(str(bold_path)).shape
    if len(shape) < 4:
        raise ValueError(f"BOLD image is not 4D: {bold_path}")
    return int(shape[3])


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def infer_reasoning_from_trial_type(series: pd.Series) -> pd.Series:
    labels = series.astype(str).str.strip().str.lower()
    return ~labels.isin(CONTROL_LABELS) & labels.ne("") & labels.ne("nan")


def load_from_trial_type(series: pd.Series) -> pd.Series:
    extracted = series.astype(str).str.strip().str.extract(LOAD_RE)["load"]
    return pd.to_numeric(extracted, errors="coerce")


def prepare_events_frame(events: pd.DataFrame, source: str) -> pd.DataFrame:
    prepared = events.copy()

    if "onset_conclusion" in prepared.columns:
        prepared["onset"] = pd.to_numeric(prepared["onset_conclusion"], errors="coerce")
    elif "onset" in prepared.columns:
        prepared["onset"] = pd.to_numeric(prepared["onset"], errors="coerce")
    else:
        raise ValueError(f"Events source has no onset or onset_conclusion column: {source}")

    if "is_reasoning" in prepared.columns:
        prepared["is_reasoning"] = as_bool(prepared["is_reasoning"])
    else:
        trial_type_col = "trial_type_corrected" if "trial_type_corrected" in prepared.columns else "trial_type"
        if trial_type_col not in prepared.columns:
            prepared["is_reasoning"] = True
        else:
            prepared["is_reasoning"] = infer_reasoning_from_trial_type(prepared[trial_type_col])

    if "load" in prepared.columns:
        prepared["load"] = pd.to_numeric(prepared["load"], errors="coerce")
    else:
        trial_type_col = "trial_type_corrected" if "trial_type_corrected" in prepared.columns else "trial_type"
        prepared["load"] = (
            load_from_trial_type(prepared[trial_type_col])
            if trial_type_col in prepared.columns
            else pd.NA
        )

    prepared["duration"] = 0.0
    return prepared


def load_events_csv(path: Path) -> dict[RunKey, EventBundle]:
    if not path.is_file():
        logging.warning("Clean events CSV not found: %s", path)
        return {}

    events = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])
    if events.empty:
        logging.warning("Clean events CSV has no rows: %s", path)
        return {}

    required = {"subject", "task", "run"}
    missing = sorted(required - set(events.columns))
    if missing:
        raise SystemExit(
            "ERROR: clean events CSV is missing required columns: " + ", ".join(missing)
        )

    prepared = prepare_events_frame(events, str(path))
    bundles: dict[RunKey, EventBundle] = {}
    for (subject, task, run), group in prepared.groupby(["subject", "task", "run"], dropna=False):
        key = normalize_key(subject, task, run)
        bundles[key] = EventBundle(events=group.copy(), source=str(path))
    return bundles


def load_events_dir(path: Path) -> dict[RunKey, EventBundle]:
    if not path.is_dir():
        return {}

    bundles: dict[RunKey, EventBundle] = {}
    for events_path in sorted(path.rglob("*events_conclusion_locked.tsv")):
        key = key_from_path(events_path)
        events = pd.read_csv(
            events_path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            na_values=[],
        )
        events["subject"] = key.subject
        events["task"] = key.task
        events["run"] = key.run
        prepared = prepare_events_frame(events, str(events_path))
        bundles[key] = EventBundle(events=prepared, source=str(events_path))
    return bundles


def load_events(fmriprep_root: Path, events_csv: Path, events_dir: Path | None) -> dict[RunKey, EventBundle]:
    csv_bundles = load_events_csv(events_csv)
    if csv_bundles:
        return csv_bundles

    fallback_dir = events_dir if events_dir is not None else fmriprep_root / "events_conclusion_locked"
    dir_bundles = load_events_dir(fallback_dir)
    if dir_bundles:
        logging.warning("Using per-run conclusion-locked events from %s", fallback_dir)
    else:
        logging.warning("No usable cleaned events found in %s or %s", events_csv, fallback_dir)
    return dir_bundles


def select_confounds(confounds_path: Path, n_scans: int) -> pd.DataFrame:
    confounds = pd.read_csv(
        confounds_path,
        sep="\t",
        na_values=MISSING_VALUE_STRINGS,
        low_memory=False,
    )
    if len(confounds) != n_scans:
        raise ValueError(
            f"Confounds rows ({len(confounds)}) do not match BOLD scans ({n_scans})"
        )

    selected_columns: list[str] = []
    for column in confounds.columns:
        lower = column.lower()
        if lower in MOTION_BASE_COLUMNS:
            selected_columns.append(column)
        elif any(lower.startswith(f"{base}_") for base in MOTION_BASE_COLUMNS):
            selected_columns.append(column)
        elif lower in EXTRA_CONFOUND_COLUMNS:
            selected_columns.append(column)
        elif lower.startswith("cosine"):
            selected_columns.append(column)
        elif lower.startswith("motion_outlier"):
            selected_columns.append(column)

    if not selected_columns:
        return pd.DataFrame(index=confounds.index)

    selected = confounds[selected_columns].apply(pd.to_numeric, errors="coerce")
    selected = selected.dropna(axis=1, how="all").fillna(0.0)
    nunique = selected.nunique(dropna=False)
    selected = selected.loc[:, nunique > 1]
    return selected


def first_level_base_row(
    *,
    key: RunKey,
    model_name: str,
    contrast_name: str,
    status: str,
    n_scans: int | pd.NA = pd.NA,
    t_r: float | pd.NA = pd.NA,
    n_events: int | pd.NA = pd.NA,
    n_2_premise: int | pd.NA = pd.NA,
    n_3_premise: int | pd.NA = pd.NA,
    n_confounds: int | pd.NA = pd.NA,
    bold_file: Path | str = "",
    events_source: str = "",
    confounds_file: Path | str = "",
    mask_file: Path | str = "",
    effect_map: Path | str = "",
    z_map: Path | str = "",
    message: str = "",
) -> dict[str, object]:
    return {
        "level": "first_level",
        "subject": key.subject,
        "task": key.task,
        "run": key.run,
        "model": model_name,
        "contrast": contrast_name,
        "status": status,
        "n_scans": n_scans,
        "t_r": t_r,
        "n_events": n_events,
        "n_2_premise": n_2_premise,
        "n_3_premise": n_3_premise,
        "n_confounds": n_confounds,
        "n_input_maps": pd.NA,
        "n_subject_maps": pd.NA,
        "bold_file": str(bold_file),
        "events_source": events_source,
        "confounds_file": str(confounds_file),
        "mask_file": str(mask_file),
        "effect_map": str(effect_map),
        "z_map": str(z_map),
        "stat_map": "",
        "message": message,
    }


def make_main_events(events: pd.DataFrame, n_scans: int, t_r: float) -> pd.DataFrame:
    scan_end = n_scans * t_r
    reasoning = events[events["is_reasoning"]].copy()
    reasoning = reasoning[reasoning["onset"].notna() & (reasoning["onset"] >= 0)]
    reasoning = reasoning[reasoning["onset"] < scan_end]
    return pd.DataFrame(
        {
            "onset": reasoning["onset"].astype(float),
            "duration": 0.0,
            "trial_type": "reasoning",
        }
    )


def make_premise_events(events: pd.DataFrame, n_scans: int, t_r: float) -> pd.DataFrame:
    scan_end = n_scans * t_r
    reasoning = events[events["is_reasoning"]].copy()
    reasoning = reasoning[reasoning["onset"].notna() & (reasoning["onset"] >= 0)]
    reasoning = reasoning[reasoning["onset"] < scan_end]
    reasoning = reasoning[reasoning["load"].isin([2, 3])]
    return pd.DataFrame(
        {
            "onset": reasoning["onset"].astype(float),
            "duration": 0.0,
            "trial_type": reasoning["load"].astype(int).map(
                {2: "premise_2", 3: "premise_3"}
            ),
        }
    )


def output_paths(out_dir: Path, key: RunKey, contrast_name: str) -> tuple[Path, Path]:
    contrast_safe = safe_name(contrast_name)
    stem = f"{key.subject}_task-{key.task}_run-{key.run}_contrast-{contrast_safe}"
    run_dir = out_dir / "first_level" / key.subject
    return run_dir / f"{stem}_effect_size.nii.gz", run_dir / f"{stem}_zmap.nii.gz"


def fit_contrast(
    *,
    bold_path: Path,
    mask_path: Path | None,
    events: pd.DataFrame,
    confounds: pd.DataFrame,
    key: RunKey,
    model_name: str,
    contrast_name: str,
    contrast_expression: str,
    out_dir: Path,
    n_scans: int,
    t_r: float,
    smoothing_fwhm: float | None,
    n_jobs: int,
    skip_existing: bool,
    dry_run: bool,
    base_counts: dict[str, int],
    events_source: str,
    confounds_path: Path,
) -> dict[str, object]:
    effect_path, z_path = output_paths(out_dir, key, contrast_name)
    n_confounds = len(confounds.columns)
    n_events = len(events)

    if n_events == 0:
        return first_level_base_row(
            key=key,
            model_name=model_name,
            contrast_name=contrast_name,
            status="SKIPPED_NO_EVENTS",
            n_scans=n_scans,
            t_r=t_r,
            n_events=0,
            n_2_premise=base_counts["n_2_premise"],
            n_3_premise=base_counts["n_3_premise"],
            n_confounds=n_confounds,
            bold_file=bold_path,
            events_source=events_source,
            confounds_file=confounds_path,
            mask_file=mask_path or "",
            message="No in-run events for this model.",
        )

    if dry_run:
        return first_level_base_row(
            key=key,
            model_name=model_name,
            contrast_name=contrast_name,
            status="DRY_RUN_READY",
            n_scans=n_scans,
            t_r=t_r,
            n_events=n_events,
            n_2_premise=base_counts["n_2_premise"],
            n_3_premise=base_counts["n_3_premise"],
            n_confounds=n_confounds,
            bold_file=bold_path,
            events_source=events_source,
            confounds_file=confounds_path,
            mask_file=mask_path or "",
            message="Inputs are matched; GLM was not fit because --dry-run was used.",
        )

    if skip_existing and effect_path.is_file() and z_path.is_file():
        return first_level_base_row(
            key=key,
            model_name=model_name,
            contrast_name=contrast_name,
            status="OK_EXISTING",
            n_scans=n_scans,
            t_r=t_r,
            n_events=n_events,
            n_2_premise=base_counts["n_2_premise"],
            n_3_premise=base_counts["n_3_premise"],
            n_confounds=n_confounds,
            bold_file=bold_path,
            events_source=events_source,
            confounds_file=confounds_path,
            mask_file=mask_path or "",
            effect_map=effect_path,
            z_map=z_path,
            message="Existing maps reused.",
        )

    effect_path.parent.mkdir(parents=True, exist_ok=True)
    model = FirstLevelModel(
        t_r=t_r,
        slice_time_ref=0.0,
        hrf_model="glover",
        drift_model=None,
        mask_img=str(mask_path) if mask_path else None,
        smoothing_fwhm=smoothing_fwhm,
        standardize=False,
        signal_scaling=0,
        noise_model="ar1",
        minimize_memory=True,
        n_jobs=n_jobs,
    )
    fit_confounds = confounds if not confounds.empty else None

    try:
        model = model.fit(str(bold_path), events=events, confounds=fit_confounds)
        effect_map = model.compute_contrast(contrast_expression, output_type="effect_size")
        z_map = model.compute_contrast(contrast_expression, output_type="z_score")
        effect_map.to_filename(str(effect_path))
        z_map.to_filename(str(z_path))
    except Exception as exc:
        logging.warning("%s %s %s failed: %s", key.subject, key.task, contrast_name, exc)
        return first_level_base_row(
            key=key,
            model_name=model_name,
            contrast_name=contrast_name,
            status="FAILED",
            n_scans=n_scans,
            t_r=t_r,
            n_events=n_events,
            n_2_premise=base_counts["n_2_premise"],
            n_3_premise=base_counts["n_3_premise"],
            n_confounds=n_confounds,
            bold_file=bold_path,
            events_source=events_source,
            confounds_file=confounds_path,
            mask_file=mask_path or "",
            message=str(exc),
        )

    return first_level_base_row(
        key=key,
        model_name=model_name,
        contrast_name=contrast_name,
        status="OK",
        n_scans=n_scans,
        t_r=t_r,
        n_events=n_events,
        n_2_premise=base_counts["n_2_premise"],
        n_3_premise=base_counts["n_3_premise"],
        n_confounds=n_confounds,
        bold_file=bold_path,
        events_source=events_source,
        confounds_file=confounds_path,
        mask_file=mask_path or "",
        effect_map=effect_path,
        z_map=z_path,
    )


def fit_run(
    *,
    bold_path: Path,
    confounds_by_key: dict[RunKey, Path],
    events_by_key: dict[RunKey, EventBundle],
    out_dir: Path,
    space: str,
    t_r_override: float | None,
    smoothing_fwhm: float | None,
    n_jobs: int,
    skip_existing: bool,
    dry_run: bool,
) -> list[dict[str, object]]:
    key = key_from_path(bold_path)
    confounds_path = confounds_by_key.get(key)
    event_bundle = events_by_key.get(key)
    mask_path = find_mask_for_bold(bold_path, space)

    try:
        n_scans = n_scans_for_bold(bold_path)
        t_r = infer_t_r(bold_path, t_r_override)
    except Exception as exc:
        return [
            first_level_base_row(
                key=key,
                model_name="setup",
                contrast_name="",
                status="SKIPPED_BAD_BOLD",
                bold_file=bold_path,
                mask_file=mask_path or "",
                message=str(exc),
            )
        ]

    if confounds_path is None:
        return [
            first_level_base_row(
                key=key,
                model_name="setup",
                contrast_name="",
                status="SKIPPED_MISSING_CONFOUNDS",
                n_scans=n_scans,
                t_r=t_r,
                bold_file=bold_path,
                mask_file=mask_path or "",
                message="No matching confounds_timeseries.tsv file.",
            )
        ]

    if event_bundle is None:
        return [
            first_level_base_row(
                key=key,
                model_name="setup",
                contrast_name="",
                status="SKIPPED_MISSING_EVENTS",
                n_scans=n_scans,
                t_r=t_r,
                bold_file=bold_path,
                confounds_file=confounds_path,
                mask_file=mask_path or "",
                message="No matching cleaned events.",
            )
        ]

    try:
        confounds = select_confounds(confounds_path, n_scans)
    except Exception as exc:
        return [
            first_level_base_row(
                key=key,
                model_name="setup",
                contrast_name="",
                status="SKIPPED_BAD_CONFOUNDS",
                n_scans=n_scans,
                t_r=t_r,
                bold_file=bold_path,
                events_source=event_bundle.source,
                confounds_file=confounds_path,
                mask_file=mask_path or "",
                message=str(exc),
            )
        ]

    main_events = make_main_events(event_bundle.events, n_scans, t_r)
    premise_events = make_premise_events(event_bundle.events, n_scans, t_r)
    n_2_premise = int((premise_events["trial_type"] == "premise_2").sum())
    n_3_premise = int((premise_events["trial_type"] == "premise_3").sum())
    base_counts = {"n_2_premise": n_2_premise, "n_3_premise": n_3_premise}

    rows = [
        fit_contrast(
            bold_path=bold_path,
            mask_path=mask_path,
            events=main_events,
            confounds=confounds,
            key=key,
            model_name="reasoning_vs_implicit_baseline",
            contrast_name="reasoning",
            contrast_expression="reasoning",
            out_dir=out_dir,
            n_scans=n_scans,
            t_r=t_r,
            smoothing_fwhm=smoothing_fwhm,
            n_jobs=n_jobs,
            skip_existing=skip_existing,
            dry_run=dry_run,
            base_counts=base_counts,
            events_source=event_bundle.source,
            confounds_path=confounds_path,
        )
    ]

    if n_2_premise > 0 and n_3_premise > 0:
        rows.append(
            fit_contrast(
                bold_path=bold_path,
                mask_path=mask_path,
                events=premise_events,
                confounds=confounds,
                key=key,
                model_name="premise_load",
                contrast_name="premise_3_gt_2",
                contrast_expression="premise_3 - premise_2",
                out_dir=out_dir,
                n_scans=n_scans,
                t_r=t_r,
                smoothing_fwhm=smoothing_fwhm,
                n_jobs=n_jobs,
                skip_existing=skip_existing,
                dry_run=dry_run,
                base_counts=base_counts,
                events_source=event_bundle.source,
                confounds_path=confounds_path,
            )
        )
    else:
        rows.append(
            first_level_base_row(
                key=key,
                model_name="premise_load",
                contrast_name="premise_3_gt_2",
                status="SKIPPED_NOT_FEASIBLE",
                n_scans=n_scans,
                t_r=t_r,
                n_events=len(premise_events),
                n_2_premise=n_2_premise,
                n_3_premise=n_3_premise,
                n_confounds=len(confounds.columns),
                bold_file=bold_path,
                events_source=event_bundle.source,
                confounds_file=confounds_path,
                mask_file=mask_path or "",
                message="Requires at least one 2-premise and one 3-premise event in the run.",
            )
        )

    return rows


def group_base_row(
    *,
    contrast_name: str,
    status: str,
    n_input_maps: int,
    n_subject_maps: int,
    effect_map: Path | str = "",
    z_map: Path | str = "",
    stat_map: Path | str = "",
    message: str = "",
) -> dict[str, object]:
    return {
        "level": "group_level",
        "subject": "",
        "task": "",
        "run": "",
        "model": "second_level_one_sample",
        "contrast": contrast_name,
        "status": status,
        "n_scans": pd.NA,
        "t_r": pd.NA,
        "n_events": pd.NA,
        "n_2_premise": pd.NA,
        "n_3_premise": pd.NA,
        "n_confounds": pd.NA,
        "n_input_maps": n_input_maps,
        "n_subject_maps": n_subject_maps,
        "bold_file": "",
        "events_source": "",
        "confounds_file": "",
        "mask_file": "",
        "effect_map": str(effect_map),
        "z_map": str(z_map),
        "stat_map": str(stat_map),
        "message": message,
    }


def fit_group_contrast(
    *,
    first_level: pd.DataFrame,
    contrast_name: str,
    selector: Callable[[pd.DataFrame], pd.Series],
    out_dir: Path,
) -> dict[str, object]:
    eligible_status = first_level["status"].isin(["OK", "OK_EXISTING"])
    selected = first_level[eligible_status & selector(first_level)].copy()
    selected = selected[selected["effect_map"].astype(str).ne("")]
    n_input_maps = len(selected)

    if selected.empty:
        return group_base_row(
            contrast_name=contrast_name,
            status="SKIPPED_NO_INPUT_MAPS",
            n_input_maps=0,
            n_subject_maps=0,
            message="No first-level effect maps available.",
        )

    subject_imgs: list[object] = []
    for _, subject_rows in selected.groupby("subject", sort=True):
        maps = subject_rows["effect_map"].astype(str).tolist()
        if len(maps) == 1:
            subject_imgs.append(maps[0])
        else:
            subject_imgs.append(mean_img(maps))

    n_subject_maps = len(subject_imgs)
    if n_subject_maps < 2:
        return group_base_row(
            contrast_name=contrast_name,
            status="SKIPPED_NOT_FEASIBLE",
            n_input_maps=n_input_maps,
            n_subject_maps=n_subject_maps,
            message="Second-level one-sample map needs at least two subjects.",
        )

    group_dir = out_dir / "group_level"
    group_dir.mkdir(parents=True, exist_ok=True)
    contrast_safe = safe_name(contrast_name)
    effect_path = group_dir / f"group_contrast-{contrast_safe}_mean_effect.nii.gz"
    z_path = group_dir / f"group_contrast-{contrast_safe}_zmap.nii.gz"
    stat_path = group_dir / f"group_contrast-{contrast_safe}_tmap.nii.gz"

    try:
        design = pd.DataFrame({"intercept": [1.0] * n_subject_maps})
        model = SecondLevelModel(smoothing_fwhm=None)
        model = model.fit(subject_imgs, design_matrix=design)
        effect_map = mean_img(subject_imgs)
        z_map = model.compute_contrast("intercept", output_type="z_score")
        stat_map = model.compute_contrast("intercept", output_type="stat")
        effect_map.to_filename(str(effect_path))
        z_map.to_filename(str(z_path))
        stat_map.to_filename(str(stat_path))
    except Exception as exc:
        logging.warning("Group contrast %s failed: %s", contrast_name, exc)
        return group_base_row(
            contrast_name=contrast_name,
            status="FAILED",
            n_input_maps=n_input_maps,
            n_subject_maps=n_subject_maps,
            message=str(exc),
        )

    return group_base_row(
        contrast_name=contrast_name,
        status="OK",
        n_input_maps=n_input_maps,
        n_subject_maps=n_subject_maps,
        effect_map=effect_path,
        z_map=z_path,
        stat_map=stat_path,
    )


def fit_group_level(summary: pd.DataFrame, out_dir: Path) -> list[dict[str, object]]:
    first_level = summary[summary["level"] == "first_level"].copy()

    group_specs: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        (
            "reasoning",
            lambda frame: frame["contrast"].eq("reasoning"),
        ),
        (
            "syllogisms_reasoning",
            lambda frame: frame["contrast"].eq("reasoning")
            & frame["task"].str.lower().eq("syllogisms"),
        ),
        (
            "transitive_reasoning",
            lambda frame: frame["contrast"].eq("reasoning")
            & frame["task"].str.lower().eq("transitive"),
        ),
        (
            "premise_3_gt_2",
            lambda frame: frame["contrast"].eq("premise_3_gt_2"),
        ),
    ]

    return [
        fit_group_contrast(
            first_level=first_level,
            contrast_name=contrast_name,
            selector=selector,
            out_dir=out_dir,
        )
        for contrast_name, selector in group_specs
    ]


def write_summary(rows: list[dict[str, object]], out_csv: Path) -> pd.DataFrame:
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if not summary.empty:
        summary = summary.sort_values(
            ["level", "subject", "task", "run", "model", "contrast"],
            kind="stable",
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    return summary


def main() -> int:
    args = parse_args()
    warnings.filterwarnings(
        "ignore",
        message="The following conditions contain events with null duration:.*",
        category=UserWarning,
    )
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    fmriprep_root = resolve_path(args.fmriprep_root)
    events_csv = resolve_path(args.events_csv)
    events_dir = resolve_path(args.events_dir) if args.events_dir is not None else None
    out_dir = resolve_path(args.out_dir)
    out_summary_csv = resolve_path(args.out_summary_csv)
    smoothing_fwhm = None if args.smoothing_fwhm == 0 else args.smoothing_fwhm

    if not fmriprep_root.is_dir():
        raise SystemExit(f"ERROR: --fmriprep-root is not a directory: {fmriprep_root}")

    bold_files = find_bold_files(fmriprep_root, args.space)
    if args.max_runs is not None:
        bold_files = bold_files[: args.max_runs]
    if not bold_files:
        raise SystemExit(f"ERROR: no preprocessed BOLD files found in {fmriprep_root}")

    confounds_files = sorted(
        path for path in fmriprep_root.rglob(CONFOUNDS_PATTERN) if path.is_file()
    )
    confounds_by_key = index_by_run(confounds_files)
    events_by_key = load_events(fmriprep_root, events_csv, events_dir)

    rows: list[dict[str, object]] = []
    for index, bold_path in enumerate(bold_files, start=1):
        key = key_from_path(bold_path)
        logging.info(
            "[%s/%s] %s %s run-%s",
            index,
            len(bold_files),
            key.subject,
            key.task,
            key.run,
        )
        rows.extend(
            fit_run(
                bold_path=bold_path,
                confounds_by_key=confounds_by_key,
                events_by_key=events_by_key,
                out_dir=out_dir,
                space=args.space,
                t_r_override=args.t_r,
                smoothing_fwhm=smoothing_fwhm,
                n_jobs=args.n_jobs,
                skip_existing=args.skip_existing,
                dry_run=args.dry_run,
            )
        )

    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if not args.no_group_level and not args.dry_run:
        rows.extend(fit_group_level(summary, out_dir))

    summary = write_summary(rows, out_summary_csv)
    status_counts = summary["status"].value_counts(dropna=False).to_dict()

    print(f"Processed {len(bold_files)} BOLD runs under {fmriprep_root}")
    print(f"Wrote GLM summary to {out_summary_csv}")
    if not args.dry_run:
        print(f"Wrote GLM maps under {out_dir}")
    print(f"Status counts: {status_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
