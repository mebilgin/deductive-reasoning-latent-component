#!/usr/bin/env python3
"""Create a per-subject index for the raw BIDS and optional fMRIPrep data.

Example
-------
python scripts/00_make_dataset_index.py
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_BIDS_ROOT = (
    Path.home() / "OneDrive" / "Desktop" / "p-noroimaging" / "ds003076"
)
DEFAULT_FMRIPREP_ROOT = (
    Path.home() / "OneDrive" / "Desktop" / "p-noroimaging" / "derivatives"
)
DEFAULT_OUT_CSV = PROJECT_ROOT / "results" / "tables" / "dataset_index.csv"

IMAGE_EXTENSIONS = {".nii", ".nii.gz"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | {".tsv"}
TASKS = (
    ("syllogisms", "Syllogisms"),
    ("transitive", "Transitive"),
)
RUNS = ("01", "02")


@dataclass(frozen=True)
class BidsRecord:
    """A parsed BIDS-like file record."""

    path: Path
    datatype: str | None
    suffix: str
    entities: dict[str, str]
    extension: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan a BIDS dataset and write a per-subject CSV showing expected "
            "raw BIDS files, events files, and optional fMRIPrep preprocessed files."
        )
    )
    parser.add_argument(
        "--bids-root",
        type=Path,
        default=DEFAULT_RAW_BIDS_ROOT,
        help=f"Path to the raw BIDS dataset root. Default: {DEFAULT_RAW_BIDS_ROOT}",
    )
    parser.add_argument(
        "--fmriprep-root",
        type=Path,
        default=DEFAULT_FMRIPREP_ROOT,
        help=(
            "Path to an fMRIPrep derivatives directory. "
            f"Default: {DEFAULT_FMRIPREP_ROOT}"
        ),
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=DEFAULT_OUT_CSV,
        help=f"Output CSV path. Default: {DEFAULT_OUT_CSV}",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def split_known_extension(filename: str) -> tuple[str, str]:
    lower_name = filename.lower()
    for extension in (".nii.gz", ".nii", ".tsv"):
        if lower_name.endswith(extension):
            return filename[: -len(extension)], extension
    return Path(filename).stem, Path(filename).suffix.lower()


def parse_bids_filename(path: Path) -> tuple[str, dict[str, str], str]:
    stem, extension = split_known_extension(path.name)
    parts = stem.split("_")
    suffix = parts[-1] if parts else ""
    entities: dict[str, str] = {}

    for part in parts[:-1]:
        if "-" not in part:
            continue
        key, value = part.split("-", 1)
        entities[key.lower()] = value

    return suffix, entities, extension


def get_datatype(path: Path) -> str | None:
    for part in reversed(path.parts):
        part_lower = part.lower()
        if part_lower in {"anat", "func"}:
            return part_lower
    return None


def normalize_label(value: str | None) -> str:
    if value is None:
        return ""
    return "".join(char for char in value.lower() if char.isalnum())


def normalize_run(value: str | None) -> str:
    if value is None:
        return ""
    return value.zfill(2) if value.isdigit() else value.lower()


def find_subject_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.lower().startswith("sub-")
    )


def find_derivative_subject_dir(root: Path, subject: str) -> Path | None:
    """Return a matching derivative subject directory from common layouts."""

    candidates = [
        root / subject,
        root / "fmriprep" / subject,
    ]

    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    one_level_matches = sorted(
        path
        for path in root.glob(f"*/{subject}")
        if path.is_dir() and path.name == subject
    )
    if len(one_level_matches) == 1:
        return one_level_matches[0]
    if len(one_level_matches) > 1:
        logging.warning(
            "Multiple fMRIPrep-like directories found for %s under %s; skipping fMRIPrep checks for this subject",
            subject,
            root,
        )
    return None


def collect_records(subject_dir: Path) -> list[BidsRecord]:
    records: list[BidsRecord] = []
    for path in subject_dir.rglob("*"):
        if not path.is_file():
            continue

        suffix, entities, extension = parse_bids_filename(path)
        if extension not in SUPPORTED_EXTENSIONS:
            continue

        records.append(
            BidsRecord(
                path=path,
                datatype=get_datatype(path),
                suffix=suffix.lower(),
                entities=entities,
                extension=extension,
            )
        )
    return records


def matches_record(
    record: BidsRecord,
    *,
    datatype: str | None = None,
    suffix: str | None = None,
    task: str | None = None,
    run: str | None = None,
    extension: str | None = None,
    image: bool = False,
    desc: str | None = None,
) -> bool:
    if datatype is not None and record.datatype != datatype:
        return False
    if suffix is not None and record.suffix != suffix.lower():
        return False
    if task is not None and normalize_label(record.entities.get("task")) != normalize_label(task):
        return False
    if run is not None and normalize_run(record.entities.get("run")) != normalize_run(run):
        return False
    if extension is not None and record.extension != extension:
        return False
    if image and record.extension not in IMAGE_EXTENSIONS:
        return False
    if desc is not None and normalize_label(record.entities.get("desc")) != normalize_label(desc):
        return False
    return True


def find_records(records: Iterable[BidsRecord], **criteria: object) -> list[BidsRecord]:
    return [record for record in records if matches_record(record, **criteria)]


def has_t1w(records: list[BidsRecord]) -> bool:
    return bool(find_records(records, datatype="anat", suffix="t1w", image=True))


def has_bold(records: list[BidsRecord], task: str, run: str) -> bool:
    return bool(
        find_records(
            records,
            datatype="func",
            suffix="bold",
            task=task,
            run=run,
            image=True,
        )
    )


def event_path_for_bold(bold_path: Path) -> Path | None:
    stem, _ = split_known_extension(bold_path.name)
    if not stem.endswith("_bold"):
        return None
    return bold_path.with_name(f"{stem[:-len('_bold')]}_events.tsv")


def has_corresponding_events(records: list[BidsRecord], task: str, run: str) -> bool:
    bold_records = find_records(
        records,
        datatype="func",
        suffix="bold",
        task=task,
        run=run,
        image=True,
    )
    if bold_records:
        expected_events = [event_path_for_bold(record.path) for record in bold_records]
        return all(path is not None and path.is_file() for path in expected_events)

    return bool(
        find_records(
            records,
            datatype="func",
            suffix="events",
            task=task,
            run=run,
            extension=".tsv",
        )
    )


def has_preprocessed_t1w(records: list[BidsRecord]) -> bool:
    return bool(
        find_records(
            records,
            datatype="anat",
            suffix="t1w",
            image=True,
            desc="preproc",
        )
    )


def has_preprocessed_bold(records: list[BidsRecord], task: str, run: str) -> bool:
    return bool(
        find_records(
            records,
            datatype="func",
            suffix="bold",
            task=task,
            run=run,
            image=True,
            desc="preproc",
        )
    )


def make_columns() -> list[str]:
    columns = ["subject", "t1w_exists"]

    for task_key, _ in TASKS:
        for run in RUNS:
            columns.extend(
                [
                    f"{task_key}_run_{run}_bold_exists",
                    f"{task_key}_run_{run}_events_exists",
                ]
            )

    columns.extend(["fmriprep_checked", "fmriprep_t1w_preproc_exists"])

    for task_key, _ in TASKS:
        for run in RUNS:
            columns.append(f"fmriprep_{task_key}_run_{run}_bold_preproc_exists")

    columns.extend(
        [
            "all_raw_bids_files_exist",
            "all_events_files_exist",
            "all_fmriprep_preproc_files_exist",
            "missing_raw_bids",
            "missing_events",
            "missing_fmriprep",
        ]
    )
    return columns


def build_subject_row(
    subject: str,
    bids_records: list[BidsRecord],
    fmriprep_records: list[BidsRecord] | None,
) -> dict[str, object]:
    row: dict[str, object] = {"subject": subject}
    missing_raw: list[str] = []
    missing_events: list[str] = []
    missing_fmriprep: list[str] = []

    row["t1w_exists"] = has_t1w(bids_records)
    if not row["t1w_exists"]:
        missing_raw.append("T1w")

    for task_key, task_label in TASKS:
        for run in RUNS:
            bold_column = f"{task_key}_run_{run}_bold_exists"
            events_column = f"{task_key}_run_{run}_events_exists"
            run_label = f"{task_label} run-{run}"

            row[bold_column] = has_bold(bids_records, task_label, run)
            row[events_column] = has_corresponding_events(bids_records, task_label, run)

            if not row[bold_column]:
                missing_raw.append(f"{run_label} BOLD")
            if not row[events_column]:
                missing_events.append(f"{run_label} events.tsv")

    fmriprep_checked = fmriprep_records is not None
    row["fmriprep_checked"] = fmriprep_checked
    if fmriprep_checked:
        row["fmriprep_t1w_preproc_exists"] = has_preprocessed_t1w(fmriprep_records)
        if not row["fmriprep_t1w_preproc_exists"]:
            missing_fmriprep.append("preprocessed T1w")

        for task_key, task_label in TASKS:
            for run in RUNS:
                column = f"fmriprep_{task_key}_run_{run}_bold_preproc_exists"
                row[column] = has_preprocessed_bold(fmriprep_records, task_label, run)
                if not row[column]:
                    missing_fmriprep.append(f"{task_label} run-{run} preprocessed BOLD")
    else:
        row["fmriprep_t1w_preproc_exists"] = ""
        for task_key, _ in TASKS:
            for run in RUNS:
                row[f"fmriprep_{task_key}_run_{run}_bold_preproc_exists"] = ""

    row["all_raw_bids_files_exist"] = not missing_raw
    row["all_events_files_exist"] = not missing_events
    row["all_fmriprep_preproc_files_exist"] = "" if not fmriprep_checked else not missing_fmriprep
    row["missing_raw_bids"] = "; ".join(missing_raw)
    row["missing_events"] = "; ".join(missing_events)
    row["missing_fmriprep"] = "; ".join(missing_fmriprep)
    return row


def write_csv(rows: list[dict[str, object]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = make_columns()
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def warn_about_missing_files(row: dict[str, object]) -> None:
    subject = row["subject"]
    if row["missing_raw_bids"]:
        logging.warning("%s missing raw BIDS files: %s", subject, row["missing_raw_bids"])
    if row["missing_events"]:
        logging.warning("%s missing events files: %s", subject, row["missing_events"])
    if row["missing_fmriprep"]:
        logging.warning("%s missing fMRIPrep files: %s", subject, row["missing_fmriprep"])


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args()

    bids_root = resolve_path(args.bids_root)
    out_csv = resolve_path(args.out_csv)

    if not bids_root.is_dir():
        raise SystemExit(f"ERROR: --bids-root is not a directory: {bids_root}")

    fmriprep_root: Path | None = None
    if args.fmriprep_root is not None:
        fmriprep_root = resolve_path(args.fmriprep_root)
        if not fmriprep_root.is_dir():
            logging.warning(
                "fMRIPrep root was provided but is not a directory; skipping checks: %s",
                fmriprep_root,
            )
            fmriprep_root = None

    subject_dirs = find_subject_dirs(bids_root)
    if not subject_dirs:
        logging.warning("No sub-* directories found in BIDS root: %s", bids_root)

    rows: list[dict[str, object]] = []
    for subject_dir in subject_dirs:
        subject = subject_dir.name
        bids_records = collect_records(subject_dir)

        fmriprep_records: list[BidsRecord] | None = None
        if fmriprep_root is not None:
            fmriprep_subject_dir = find_derivative_subject_dir(fmriprep_root, subject)
            if fmriprep_subject_dir is not None:
                fmriprep_records = collect_records(fmriprep_subject_dir)
            else:
                logging.warning(
                    "%s not found in fMRIPrep root; marking fMRIPrep checks as missing",
                    subject,
                )
                fmriprep_records = []

        row = build_subject_row(subject, bids_records, fmriprep_records)
        warn_about_missing_files(row)
        rows.append(row)

    write_csv(rows, out_csv)
    print(f"Wrote {len(rows)} subject rows to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
