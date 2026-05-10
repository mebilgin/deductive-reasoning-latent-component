#!/usr/bin/env python3
"""Clean OpenNeuro ds003076 BIDS event files into one long table.

Examples
--------
python scripts/02_clean_events.py

python scripts/02_clean_events.py \
    --out-clean-csv data/derivatives/events_clean/all_events_clean.csv \
    --out-qc-csv results/tables/events_qc_summary.csv
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIDS_ROOT = Path.home() / "OneDrive" / "Desktop" / "p-noroimaging" / "ds003076"
DEFAULT_CLEAN_CSV = PROJECT_ROOT / "data" / "derivatives" / "events_clean" / "all_events_clean.csv"
DEFAULT_QC_CSV = PROJECT_ROOT / "results" / "tables" / "events_qc_summary.csv"

EXPECTED_TASKS = ("Syllogisms", "Transitive")
EXPECTED_RUNS = ("01", "02")
EXPECTED_REASONING_TRIALS = 36
EXPECTED_NULL_TRIALS = 18
CONCLUSION_OFFSET_SECONDS = 6.0

INPUT_COLUMNS = (
    "onset",
    "duration",
    "trial_type",
    "accuracy",
    "response_time",
    "premise1",
    "premise2",
    "premise3",
    "conclusion",
    "stim_file",
)

CLEAN_COLUMNS = (
    "subject",
    "task",
    "run",
    "trial_index",
    "onset_original",
    "onset_conclusion",
    "duration_original",
    "trial_type_original",
    "trial_type_corrected",
    "load",
    "validity",
    "polarity",
    "is_reasoning",
    "is_null",
    "accuracy",
    "response_time",
    "premise1",
    "premise2",
    "premise3",
    "conclusion",
    "stim_file",
)

INTERNAL_SOURCE_COLUMN = "_events_file"
QC_COLUMNS = (
    "subject",
    "task",
    "n_event_files",
    "runs_present",
    "missing_runs",
    "n_total_trials",
    "n_reasoning_trials",
    "n_null_trials",
    "expected_reasoning_trials",
    "expected_null_trials",
    "expected_counts_ok",
    "event_files",
    "qc_message",
)

BIDS_ENTITY_RE = re.compile(r"(?:^|_)(?P<key>[A-Za-z0-9]+)-(?P<value>[^_]+)")
CONDITION_RE = re.compile(
    r"^(?P<load>[0-9]+)_(?P<validity>true|false)_(?P<polarity>affirm|negate)$",
    re.IGNORECASE,
)
TRANSITIVE_STIM_RE = re.compile(
    r"^.+_(?P<condition>[0-9]+_(?:true|false)_(?:affirm|negate))(?:\.[^.]+)?$",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read ds003076 *_events.tsv files, correct Transitive trial labels "
            "from stim_file, validate expected counts, and write clean/QC CSVs."
        )
    )
    parser.add_argument(
        "--bids-root",
        type=Path,
        default=DEFAULT_BIDS_ROOT,
        help=f"Raw BIDS dataset root. Default: {DEFAULT_BIDS_ROOT}",
    )
    parser.add_argument(
        "--out-clean-csv",
        type=Path,
        default=DEFAULT_CLEAN_CSV,
        help=f"Clean long-format events CSV. Default: {DEFAULT_CLEAN_CSV}",
    )
    parser.add_argument(
        "--out-qc-csv",
        type=Path,
        default=DEFAULT_QC_CSV,
        help=f"QC summary CSV. Default: {DEFAULT_QC_CSV}",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with a non-zero status if expected trial counts fail.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def parse_bids_entities(path: Path) -> dict[str, str]:
    """Parse simple key-value BIDS entities from an events filename."""

    name = path.name
    if name.endswith("_events.tsv"):
        name = name[: -len("_events.tsv")]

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
    if not value:
        return "unknown"
    for expected_task in EXPECTED_TASKS:
        if value.lower() == expected_task.lower():
            return expected_task
    return value


def canonical_run(value: str | None) -> str:
    if not value:
        return "unknown"
    return value.zfill(2) if value.isdigit() else value


def clean_string(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if text == "" or text.lower() in {"n/a", "na", "nan"}:
        return pd.NA
    return text


def lower_clean_string(value: object) -> str:
    cleaned = clean_string(value)
    if pd.isna(cleaned):
        return ""
    return str(cleaned).lower()


def read_events_file(path: Path) -> pd.DataFrame:
    try:
        events = pd.read_csv(
            path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            na_values=[],
        )
    except Exception as exc:
        raise ValueError(f"Could not read events file {path}: {exc}") from exc

    missing_columns = [column for column in INPUT_COLUMNS if column not in events.columns]
    if missing_columns:
        logging.warning("%s missing columns: %s", path, ", ".join(missing_columns))
        for column in missing_columns:
            events[column] = pd.NA

    return events.loc[:, list(INPUT_COLUMNS)].copy()


def is_null_trial(trial_type: object) -> bool:
    return lower_clean_string(trial_type) in {"control", "null"}


def parse_transitive_condition_from_stim_file(stim_file: object) -> str | None:
    cleaned = clean_string(stim_file)
    if pd.isna(cleaned):
        return None

    stim_name = Path(str(cleaned).replace("\\", "/")).name
    match = TRANSITIVE_STIM_RE.match(stim_name)
    if not match:
        return None
    return match.group("condition").lower()


def condition_from_trial_type(trial_type: object) -> str | None:
    cleaned = clean_string(trial_type)
    if pd.isna(cleaned):
        return None
    condition = str(cleaned).lower()
    if CONDITION_RE.match(condition):
        return condition
    return None


def corrected_trial_type(
    *,
    task: str,
    trial_type: object,
    stim_file: object,
    source_path: Path,
    row_number: int,
) -> str:
    if is_null_trial(trial_type):
        return "null"

    if task.lower() == "transitive":
        condition = parse_transitive_condition_from_stim_file(stim_file)
        if condition is not None:
            return condition

        fallback = condition_from_trial_type(trial_type)
        if fallback is not None:
            logging.warning(
                "%s row %s: could not parse Transitive condition from stim_file=%r; using trial_type=%r",
                source_path,
                row_number,
                stim_file,
                trial_type,
            )
            return fallback

        logging.warning(
            "%s row %s: could not parse Transitive condition from stim_file=%r or trial_type=%r",
            source_path,
            row_number,
            stim_file,
            trial_type,
        )
        return "unknown"

    if task.lower() == "syllogisms":
        condition = condition_from_trial_type(trial_type)
        if condition is not None:
            return condition
        logging.warning(
            "%s row %s: unexpected Syllogisms trial_type=%r",
            source_path,
            row_number,
            trial_type,
        )
        return lower_clean_string(trial_type) or "unknown"

    condition = condition_from_trial_type(trial_type)
    return condition if condition is not None else (lower_clean_string(trial_type) or "unknown")


def parse_condition_parts(condition: str) -> tuple[object, object, object]:
    if condition == "null":
        return pd.NA, pd.NA, pd.NA

    match = CONDITION_RE.match(condition)
    if not match:
        return pd.NA, pd.NA, pd.NA

    return (
        int(match.group("load")),
        match.group("validity").lower(),
        match.group("polarity").lower(),
    )


def clean_one_events_file(path: Path) -> pd.DataFrame:
    entities = parse_bids_entities(path)
    subject = canonical_subject(entities.get("sub"))
    task = canonical_task(entities.get("task"))
    run = canonical_run(entities.get("run"))
    events = read_events_file(path)

    onset_original = pd.to_numeric(events["onset"], errors="coerce")
    duration_original = pd.to_numeric(events["duration"], errors="coerce")
    accuracy = pd.to_numeric(events["accuracy"].map(clean_string), errors="coerce")
    response_time = pd.to_numeric(events["response_time"].map(clean_string), errors="coerce")

    trial_type_original = events["trial_type"].map(clean_string)
    stim_file = events["stim_file"].map(clean_string)
    corrected = [
        corrected_trial_type(
            task=task,
            trial_type=trial_type,
            stim_file=stim,
            source_path=path,
            row_number=row_index + 2,
        )
        for row_index, (trial_type, stim) in enumerate(zip(trial_type_original, stim_file))
    ]
    is_null = [condition == "null" for condition in corrected]
    is_reasoning = [not value for value in is_null]
    condition_parts = [parse_condition_parts(condition) for condition in corrected]

    clean_events = pd.DataFrame(
        {
            "subject": subject,
            "task": task,
            "run": run,
            "trial_index": range(1, len(events) + 1),
            "onset_original": onset_original,
            "duration_original": duration_original,
            "trial_type_original": trial_type_original,
            "trial_type_corrected": corrected,
            "load": [parts[0] for parts in condition_parts],
            "validity": [parts[1] for parts in condition_parts],
            "polarity": [parts[2] for parts in condition_parts],
            "is_reasoning": is_reasoning,
            "is_null": is_null,
            "accuracy": accuracy,
            "response_time": response_time,
            "premise1": events["premise1"].map(clean_string),
            "premise2": events["premise2"].map(clean_string),
            "premise3": events["premise3"].map(clean_string),
            "conclusion": events["conclusion"].map(clean_string),
            "stim_file": stim_file,
            INTERNAL_SOURCE_COLUMN: str(path),
        }
    )

    clean_events["onset_conclusion"] = pd.NA
    clean_events.loc[clean_events["is_reasoning"], "onset_conclusion"] = (
        clean_events.loc[clean_events["is_reasoning"], "onset_original"]
        + CONCLUSION_OFFSET_SECONDS
    )

    invalid_reasoning = clean_events[
        clean_events["is_reasoning"]
        & (
            clean_events["load"].isna()
            | clean_events["validity"].isna()
            | clean_events["polarity"].isna()
        )
    ]
    if not invalid_reasoning.empty:
        logging.warning(
            "%s has %s reasoning rows with unparseable corrected trial types",
            path,
            len(invalid_reasoning),
        )

    return clean_events.loc[:, list(CLEAN_COLUMNS) + [INTERNAL_SOURCE_COLUMN]]


def find_events_files(bids_root: Path) -> list[Path]:
    return sorted(path for path in bids_root.rglob("*_events.tsv") if path.is_file())


def collect_clean_events(events_files: list[Path]) -> pd.DataFrame:
    clean_tables: list[pd.DataFrame] = []
    for path in events_files:
        clean_tables.append(clean_one_events_file(path))

    if not clean_tables:
        return pd.DataFrame(columns=list(CLEAN_COLUMNS) + [INTERNAL_SOURCE_COLUMN])

    return pd.concat(clean_tables, ignore_index=True)


def make_empty_qc_summary() -> pd.DataFrame:
    return pd.DataFrame(columns=QC_COLUMNS)


def format_runs(values: pd.Series) -> str:
    runs = sorted(str(value) for value in values.dropna().unique() if str(value) != "unknown")
    return ";".join(runs)


def format_event_files(values: pd.Series) -> str:
    files = sorted(str(value) for value in values.dropna().unique())
    return ";".join(files)


def make_qc_summary(clean_events: pd.DataFrame) -> pd.DataFrame:
    if clean_events.empty:
        return make_empty_qc_summary()

    subjects = sorted(clean_events["subject"].dropna().unique())
    observed_tasks = sorted(clean_events["task"].dropna().unique())
    task_order = list(EXPECTED_TASKS) + [
        task for task in observed_tasks if task not in EXPECTED_TASKS
    ]

    rows: list[dict[str, object]] = []
    for subject in subjects:
        for task in task_order:
            subset = clean_events[
                (clean_events["subject"] == subject) & (clean_events["task"] == task)
            ]
            if subset.empty and task not in EXPECTED_TASKS:
                continue

            runs_present = format_runs(subset["run"])
            present_run_set = set(runs_present.split(";")) if runs_present else set()
            missing_runs = sorted(set(EXPECTED_RUNS) - present_run_set) if task in EXPECTED_TASKS else []
            n_reasoning = int(subset["is_reasoning"].sum()) if not subset.empty else 0
            n_null = int(subset["is_null"].sum()) if not subset.empty else 0
            expected_counts_ok = (
                n_reasoning == EXPECTED_REASONING_TRIALS
                and n_null == EXPECTED_NULL_TRIALS
                and not missing_runs
            )

            messages: list[str] = []
            if missing_runs:
                messages.append(f"missing runs: {','.join(missing_runs)}")
            if n_reasoning != EXPECTED_REASONING_TRIALS:
                messages.append(
                    f"reasoning trials {n_reasoning} != {EXPECTED_REASONING_TRIALS}"
                )
            if n_null != EXPECTED_NULL_TRIALS:
                messages.append(f"null trials {n_null} != {EXPECTED_NULL_TRIALS}")
            if not messages:
                messages.append("ok")

            row = {
                "subject": subject,
                "task": task,
                "n_event_files": int(subset[INTERNAL_SOURCE_COLUMN].nunique())
                if not subset.empty
                else 0,
                "runs_present": runs_present,
                "missing_runs": ";".join(missing_runs),
                "n_total_trials": int(len(subset)),
                "n_reasoning_trials": n_reasoning,
                "n_null_trials": n_null,
                "expected_reasoning_trials": EXPECTED_REASONING_TRIALS,
                "expected_null_trials": EXPECTED_NULL_TRIALS,
                "expected_counts_ok": expected_counts_ok,
                "event_files": format_event_files(subset[INTERNAL_SOURCE_COLUMN])
                if not subset.empty
                else "",
                "qc_message": "; ".join(messages),
            }
            rows.append(row)

            if not expected_counts_ok:
                logging.warning(
                    "%s %s count validation failed: %s",
                    subject,
                    task,
                    row["qc_message"],
                )

    return pd.DataFrame(rows, columns=QC_COLUMNS)


def run_sub1001_sanity_checks(clean_events: pd.DataFrame, qc_summary: pd.DataFrame) -> bool | None:
    subject = "sub-1001"
    if clean_events.empty or subject not in set(clean_events["subject"]):
        logging.info("%s files not available; skipping subject-specific sanity checks", subject)
        return None

    sub_events = clean_events[clean_events["subject"] == subject]
    sub_qc = qc_summary[qc_summary["subject"] == subject]
    expected_total = len(EXPECTED_TASKS) * (EXPECTED_REASONING_TRIALS + EXPECTED_NULL_TRIALS)
    total_ok = len(sub_events) == expected_total
    counts_ok = bool(sub_qc["expected_counts_ok"].all()) if not sub_qc.empty else False

    transitive = sub_events[
        (sub_events["task"] == "Transitive") & (sub_events["is_reasoning"])
    ]
    correction_changes = int(
        (
            transitive["trial_type_original"].astype(str).str.lower()
            != transitive["trial_type_corrected"].astype(str).str.lower()
        ).sum()
    )
    transitive_corrections_ok = correction_changes > 0

    if total_ok and counts_ok and transitive_corrections_ok:
        print(
            f"sub-1001 sanity checks passed "
            f"({len(sub_events)} rows; {correction_changes} Transitive corrections)."
        )
        return True

    if not total_ok:
        logging.warning(
            "%s sanity check failed: total rows %s != %s",
            subject,
            len(sub_events),
            expected_total,
        )
    if not counts_ok:
        logging.warning("%s sanity check failed: expected count QC did not pass", subject)
    if not transitive_corrections_ok:
        logging.warning(
            "%s sanity check failed: no Transitive trial_type corrections were detected",
            subject,
        )
    return False


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep="")


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args()

    bids_root = resolve_path(args.bids_root)
    clean_csv = resolve_path(args.out_clean_csv)
    qc_csv = resolve_path(args.out_qc_csv)

    if not bids_root.is_dir():
        raise SystemExit(f"ERROR: --bids-root is not a directory: {bids_root}")

    events_files = find_events_files(bids_root)
    if not events_files:
        logging.warning("No *_events.tsv files found under %s", bids_root)

    clean_events = collect_clean_events(events_files)
    qc_summary = make_qc_summary(clean_events)
    run_sub1001_sanity_checks(clean_events, qc_summary)

    write_csv(clean_events.loc[:, CLEAN_COLUMNS], clean_csv)
    write_csv(qc_summary, qc_csv)

    print(f"Wrote {len(clean_events)} cleaned event rows to {clean_csv}")
    print(f"Wrote {len(qc_summary)} QC summary rows to {qc_csv}")

    if args.strict and not qc_summary.empty and not bool(qc_summary["expected_counts_ok"].all()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
