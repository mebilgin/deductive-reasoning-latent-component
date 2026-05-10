#!/usr/bin/env python3
"""Estimate conclusion-locked trial-wise beta maps with LSS GLMs.

For each subject/task/run, each reasoning trial is estimated in a separate
first-level model with one target regressor and one nuisance regressor for all
other reasoning trials. Control/null events are included as an additional
nuisance regressor when present.

Examples
--------
python scripts/05_trialwise_beta_lss.py

python scripts/05_trialwise_beta_lss.py --dry-run --max-runs 2

python scripts/05_trialwise_beta_lss.py --max-runs 1 --max-trials-per-run 2 --overwrite
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import pandas as pd
from nilearn.glm.first_level import FirstLevelModel
from nilearn.image import concat_imgs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_FMRIPREP_ROOT = (
    Path.home() / "OneDrive" / "Desktop" / "p-noroimaging" / "derivatives"
)
REPO_FMRIPREP_ROOT = PROJECT_ROOT / "data" / "fmriprep"
DEFAULT_EVENTS_CSV = (
    PROJECT_ROOT / "data" / "derivatives" / "events_clean" / "all_events_clean.csv"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "trialwise_betas_lss"
DEFAULT_INDEX_CSV = PROJECT_ROOT / "results" / "tables" / "beta_index.csv"

BOLD_PATTERN = "*desc-preproc_bold.nii.gz"
CONFOUNDS_PATTERN = "*confounds_timeseries.tsv"
DEFAULT_SPACE = "MNI152NLin2009cAsym"
BIDS_ENTITY_RE = re.compile(r"(?:^|_)(?P<key>[A-Za-z0-9]+)-(?P<value>[^_]+)")
LOAD_RE = re.compile(r"^(?P<load>[23])(?:_|$)")
TRIAL_INDEX_RE = re.compile(r"(\d+)$")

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

TARGET_CONDITION = "target_trial"
OTHER_REASONING_CONDITION = "other_reasoning"
CONTROL_CONDITION = "null_control"

INDEX_COLUMNS = (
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
            "Estimate conclusion-locked trial-wise LSS beta maps from fMRIPrep "
            "BOLD files, fMRIPrep confounds, and cleaned events."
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
        help=f"Directory for 4D trial-wise beta files. Default: {DEFAULT_OUT_DIR}",
    )
    parser.add_argument(
        "--out-index-csv",
        type=Path,
        default=DEFAULT_INDEX_CSV,
        help=f"Output beta index CSV. Default: {DEFAULT_INDEX_CSV}",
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
        "--max-trials-per-run",
        type=int,
        default=None,
        help="Fit only the first N reasoning trials in each run, useful for smoke tests.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Refit runs even when their 4D beta file already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check matching and write beta_index rows without fitting GLMs.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-run and per-trial progress messages.",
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


def fill_trial_index(prepared: pd.DataFrame) -> pd.Series:
    if "trial_index" in prepared.columns:
        numeric = pd.to_numeric(prepared["trial_index"], errors="coerce")
        if numeric.notna().any():
            return numeric.astype("Int64")

    if "trial_id" in prepared.columns:
        extracted = prepared["trial_id"].astype(str).str.extract(TRIAL_INDEX_RE)[0]
        numeric = pd.to_numeric(extracted, errors="coerce")
        if numeric.notna().any():
            return numeric.astype("Int64")

    return pd.Series(range(1, len(prepared) + 1), index=prepared.index, dtype="Int64")


def prepare_events_frame(events: pd.DataFrame, source: str) -> pd.DataFrame:
    prepared = events.copy()

    if "onset_conclusion" in prepared.columns:
        prepared["onset_conclusion"] = pd.to_numeric(
            prepared["onset_conclusion"], errors="coerce"
        )
        prepared["onset"] = prepared["onset_conclusion"]
    elif "onset" in prepared.columns:
        prepared["onset"] = pd.to_numeric(prepared["onset"], errors="coerce")
        prepared["onset_conclusion"] = prepared["onset"]
    else:
        raise ValueError(f"Events source has no onset or onset_conclusion column: {source}")

    if "is_reasoning" in prepared.columns:
        prepared["is_reasoning"] = as_bool(prepared["is_reasoning"])
    else:
        trial_type_col = "trial_type_corrected" if "trial_type_corrected" in prepared.columns else "trial_type"
        if trial_type_col in prepared.columns:
            prepared["is_reasoning"] = infer_reasoning_from_trial_type(prepared[trial_type_col])
        else:
            prepared["is_reasoning"] = True

    if "load" in prepared.columns:
        prepared["load"] = pd.to_numeric(prepared["load"], errors="coerce")
    else:
        trial_type_col = "trial_type_corrected" if "trial_type_corrected" in prepared.columns else "trial_type"
        prepared["load"] = (
            load_from_trial_type(prepared[trial_type_col])
            if trial_type_col in prepared.columns
            else pd.NA
        )

    for column in [
        "trial_id",
        "trial_type",
        "trial_type_original",
        "trial_type_corrected",
        "validity",
        "polarity",
        "accuracy",
        "response_time",
        "stim_file",
    ]:
        if column not in prepared.columns:
            prepared[column] = ""

    prepared["trial_index"] = fill_trial_index(prepared)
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


def beta_file_path(out_dir: Path, key: RunKey) -> Path:
    run_dir = out_dir / key.subject
    return (
        run_dir
        / f"{key.subject}_task-{key.task}_run-{key.run}_desc-lssTrialBetas_beta.nii.gz"
    )


def in_run_events(events: pd.DataFrame, n_scans: int, t_r: float) -> pd.DataFrame:
    scan_end = n_scans * t_r
    filtered = events[events["onset"].notna() & (events["onset"] >= 0)].copy()
    filtered = filtered[filtered["onset"] < scan_end]
    filtered = filtered.sort_values(["onset", "trial_index"], kind="stable")
    return filtered.reset_index(drop=True)


def make_lss_events(
    *,
    target_position: int,
    reasoning: pd.DataFrame,
    control: pd.DataFrame,
) -> pd.DataFrame:
    target = reasoning.iloc[[target_position]].copy()
    other = reasoning.drop(reasoning.index[target_position]).copy()

    event_frames = [
        pd.DataFrame(
            {
                "onset": target["onset"].astype(float),
                "duration": 0.0,
                "trial_type": TARGET_CONDITION,
            }
        )
    ]

    if not other.empty:
        event_frames.append(
            pd.DataFrame(
                {
                    "onset": other["onset"].astype(float),
                    "duration": 0.0,
                    "trial_type": OTHER_REASONING_CONDITION,
                }
            )
        )

    if not control.empty:
        event_frames.append(
            pd.DataFrame(
                {
                    "onset": control["onset"].astype(float),
                    "duration": 0.0,
                    "trial_type": CONTROL_CONDITION,
                }
            )
        )

    lss_events = pd.concat(event_frames, ignore_index=True)
    return lss_events.sort_values("onset", kind="stable").reset_index(drop=True)


def metadata_value(row: pd.Series, column: str) -> object:
    if column not in row:
        return ""
    value = row[column]
    if pd.isna(value):
        return ""
    return value


def make_index_row(
    *,
    key: RunKey,
    trial: pd.Series,
    volume_index: int,
    n_reasoning_trials: int,
    n_control_trials: int,
    n_scans: int,
    t_r: float,
    n_confounds: int,
    status: str,
    message: str,
    beta_file: Path,
    bold_file: Path,
    events_source: str,
    confounds_file: Path,
    mask_file: Path | None,
) -> dict[str, object]:
    return {
        "subject": key.subject,
        "task": key.task,
        "run": key.run,
        "beta_volume_index": volume_index,
        "beta_volume_number": volume_index + 1,
        "trial_index": metadata_value(trial, "trial_index"),
        "trial_id": metadata_value(trial, "trial_id"),
        "onset_conclusion": metadata_value(trial, "onset_conclusion"),
        "duration": 0.0,
        "trial_type_original": metadata_value(trial, "trial_type_original"),
        "trial_type_corrected": metadata_value(trial, "trial_type_corrected"),
        "trial_type": metadata_value(trial, "trial_type"),
        "load": metadata_value(trial, "load"),
        "validity": metadata_value(trial, "validity"),
        "polarity": metadata_value(trial, "polarity"),
        "accuracy": metadata_value(trial, "accuracy"),
        "response_time": metadata_value(trial, "response_time"),
        "stim_file": metadata_value(trial, "stim_file"),
        "n_reasoning_trials": n_reasoning_trials,
        "n_control_trials": n_control_trials,
        "n_scans": n_scans,
        "t_r": t_r,
        "n_confounds": n_confounds,
        "status": status,
        "message": message,
        "beta_file": str(beta_file),
        "bold_file": str(bold_file),
        "events_source": events_source,
        "confounds_file": str(confounds_file),
        "mask_file": str(mask_file or ""),
    }


def skipped_rows(
    *,
    key: RunKey,
    beta_file: Path,
    bold_file: Path,
    events_source: str = "",
    confounds_file: Path | str = "",
    mask_file: Path | None = None,
    status: str,
    message: str,
) -> list[dict[str, object]]:
    row = {column: "" for column in INDEX_COLUMNS}
    row.update(
        {
            "subject": key.subject,
            "task": key.task,
            "run": key.run,
            "status": status,
            "message": message,
            "beta_file": str(beta_file),
            "bold_file": str(bold_file),
            "events_source": events_source,
            "confounds_file": str(confounds_file),
            "mask_file": str(mask_file or ""),
        }
    )
    return [row]


def fit_lss_run(
    *,
    bold_path: Path,
    confounds_by_key: dict[RunKey, Path],
    events_by_key: dict[RunKey, EventBundle],
    out_dir: Path,
    space: str,
    t_r_override: float | None,
    smoothing_fwhm: float | None,
    n_jobs: int,
    max_trials_per_run: int | None,
    overwrite: bool,
    dry_run: bool,
) -> list[dict[str, object]]:
    key = key_from_path(bold_path)
    beta_path = beta_file_path(out_dir, key)
    confounds_path = confounds_by_key.get(key)
    event_bundle = events_by_key.get(key)
    mask_path = find_mask_for_bold(bold_path, space)

    try:
        n_scans = n_scans_for_bold(bold_path)
        t_r = infer_t_r(bold_path, t_r_override)
    except Exception as exc:
        return skipped_rows(
            key=key,
            beta_file=beta_path,
            bold_file=bold_path,
            mask_file=mask_path,
            status="SKIPPED_BAD_BOLD",
            message=str(exc),
        )

    if confounds_path is None:
        return skipped_rows(
            key=key,
            beta_file=beta_path,
            bold_file=bold_path,
            mask_file=mask_path,
            status="SKIPPED_MISSING_CONFOUNDS",
            message="No matching confounds_timeseries.tsv file.",
        )

    if event_bundle is None:
        return skipped_rows(
            key=key,
            beta_file=beta_path,
            bold_file=bold_path,
            confounds_file=confounds_path,
            mask_file=mask_path,
            status="SKIPPED_MISSING_EVENTS",
            message="No matching cleaned events.",
        )

    try:
        confounds = select_confounds(confounds_path, n_scans)
    except Exception as exc:
        return skipped_rows(
            key=key,
            beta_file=beta_path,
            bold_file=bold_path,
            events_source=event_bundle.source,
            confounds_file=confounds_path,
            mask_file=mask_path,
            status="SKIPPED_BAD_CONFOUNDS",
            message=str(exc),
        )

    run_events = in_run_events(event_bundle.events, n_scans, t_r)
    reasoning = run_events[run_events["is_reasoning"]].copy().reset_index(drop=True)
    control = run_events[~run_events["is_reasoning"]].copy().reset_index(drop=True)
    if max_trials_per_run is not None:
        reasoning = reasoning.head(max_trials_per_run).copy()

    n_reasoning_trials = len(reasoning)
    n_control_trials = len(control)
    n_confounds = len(confounds.columns)

    if n_reasoning_trials == 0:
        return skipped_rows(
            key=key,
            beta_file=beta_path,
            bold_file=bold_path,
            events_source=event_bundle.source,
            confounds_file=confounds_path,
            mask_file=mask_path,
            status="SKIPPED_NO_REASONING_TRIALS",
            message="No reasoning trials with valid conclusion-locked onsets in this run.",
        )

    def planned_rows(status: str, message: str) -> list[dict[str, object]]:
        return [
            make_index_row(
                key=key,
                trial=trial,
                volume_index=volume_index,
                n_reasoning_trials=n_reasoning_trials,
                n_control_trials=n_control_trials,
                n_scans=n_scans,
                t_r=t_r,
                n_confounds=n_confounds,
                status=status,
                message=message,
                beta_file=beta_path,
                bold_file=bold_path,
                events_source=event_bundle.source,
                confounds_file=confounds_path,
                mask_file=mask_path,
            )
            for volume_index, (_, trial) in enumerate(reasoning.iterrows())
        ]

    if beta_path.is_file() and not overwrite and not dry_run:
        message = "Existing 4D beta file found; skipped because --overwrite was not passed."
        status = "SKIPPED_EXISTING"
        try:
            existing_shape = nib.load(str(beta_path)).shape
            if len(existing_shape) >= 4 and int(existing_shape[3]) != n_reasoning_trials:
                status = "SKIPPED_EXISTING_MISMATCH"
                message += (
                    f" Existing file has {existing_shape[3]} volumes, "
                    f"but current event selection has {n_reasoning_trials} trials."
                )
        except Exception as exc:
            message += f" Could not inspect existing file: {exc}"
        return planned_rows(status, message)

    if dry_run:
        return planned_rows("DRY_RUN_READY", "Inputs are matched; GLMs were not fit.")

    beta_path.parent.mkdir(parents=True, exist_ok=True)
    beta_imgs = []
    fit_confounds = confounds if not confounds.empty else None

    for target_position, (_, trial) in enumerate(reasoning.iterrows()):
        logging.info(
            "%s %s run-%s trial %s/%s",
            key.subject,
            key.task,
            key.run,
            target_position + 1,
            n_reasoning_trials,
        )
        lss_events = make_lss_events(
            target_position=target_position,
            reasoning=reasoning,
            control=control,
        )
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
        try:
            model = model.fit(str(bold_path), events=lss_events, confounds=fit_confounds)
            beta_imgs.append(
                model.compute_contrast(TARGET_CONDITION, output_type="effect_size")
            )
        except Exception as exc:
            logging.warning(
                "%s %s run-%s target trial %s failed: %s",
                key.subject,
                key.task,
                key.run,
                target_position + 1,
                exc,
            )
            return planned_rows(
                "FAILED",
                f"LSS fit failed at beta volume {target_position}: {exc}",
            )

    try:
        beta_4d = concat_imgs(beta_imgs, auto_resample=False)
        beta_4d.to_filename(str(beta_path))
    except Exception as exc:
        logging.warning("%s %s run-%s save failed: %s", key.subject, key.task, key.run, exc)
        return planned_rows("FAILED_SAVE", f"Could not save 4D beta image: {exc}")

    return planned_rows("OK", "")


def write_index(rows: list[dict[str, object]], out_csv: Path) -> pd.DataFrame:
    index = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    if not index.empty:
        index = index.sort_values(
            ["subject", "task", "run", "beta_volume_index"],
            kind="stable",
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out_csv, index=False)
    return index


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
    out_index_csv = resolve_path(args.out_index_csv)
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
            fit_lss_run(
                bold_path=bold_path,
                confounds_by_key=confounds_by_key,
                events_by_key=events_by_key,
                out_dir=out_dir,
                space=args.space,
                t_r_override=args.t_r,
                smoothing_fwhm=smoothing_fwhm,
                n_jobs=args.n_jobs,
                max_trials_per_run=args.max_trials_per_run,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        )

    beta_index = write_index(rows, out_index_csv)
    status_counts = beta_index["status"].value_counts(dropna=False).to_dict()
    n_ok_volumes = int(beta_index["status"].isin(["OK", "SKIPPED_EXISTING"]).sum())

    print(f"Processed {len(bold_files)} BOLD runs under {fmriprep_root}")
    print(f"Wrote beta index to {out_index_csv}")
    if not args.dry_run:
        print(f"Wrote/resumed 4D LSS beta files under {out_dir}")
    print(f"Indexed beta volumes: {n_ok_volumes}")
    print(f"Status counts: {status_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
