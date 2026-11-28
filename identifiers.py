"""Translate opaque query identifiers for component CLIs that require int64 IDs."""
import csv
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .combine import FIELDS, csv_rows
else:
    from combine import FIELDS, csv_rows


def integer_key(value):
    try:
        number = int(value)
        return 0 <= number < 2**63 and str(number) == value
    except (ValueError, TypeError):
        return False


def numeric_map(values):
    ordered = dict.fromkeys(values)
    if all(integer_key(value) for value in ordered):
        return {}
    return {value: str(position) for position, value in enumerate(ordered)}


def task_of(path):
    if path.name in {"task_a_rows.csv", "sample_submission_a.csv"}:
        return "a"
    if path.name in {"task_b_rows.csv", "sample_submission_b.csv", "sample_submission_c.csv"}:
        return "b"
    return None


@contextmanager
def native_identifiers(query):
    data = {task: csv_rows(query / f"task_{task}_rows.csv") for task in "ab"}
    row_maps = {}
    for task, records in data.items():
        ids = [r["row_id"] for r in records]
        if not ids or not all(ids) or len(ids) != len(set(ids)):
            raise ValueError(f"Missing or duplicate Task {task.upper()} row IDs")
        row_maps[task] = numeric_map(ids)
    windows = numeric_map(r["window_id"] for records in data.values() for r in records)
    inverse = {task: {v: k for k, v in mapping.items()} for task, mapping in row_maps.items()}
    if not any(row_maps.values()) and not windows:
        yield query, inverse
        return
    with TemporaryDirectory(prefix="feeder24-keys-") as directory:
        root = Path(directory)
        inputs = root / "test"
        inputs.mkdir()
        for name in ("feeders.csv", "calendar.csv"):
            shutil.copyfile(query.parent / name, root / name)
        for source in sorted(query.glob("*.csv")):
            task = task_of(source)
            with source.open(encoding="utf-8-sig", newline="") as src:
                reader = csv.DictReader(src)
                translate_rows = task and row_maps[task]
                translate_windows = windows and "window_id" in reader.fieldnames
                target = inputs / source.name
                if not translate_rows and not translate_windows:
                    shutil.copyfile(source, target)
                    continue
                with target.open("w", encoding="utf-8", newline="") as dest:
                    writer = csv.DictWriter(dest, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    for row in reader:
                        if translate_rows:
                            row["row_id"] = row_maps[task][row["row_id"]]
                        if translate_windows:
                            name = row["window_id"]
                            if name not in windows:
                                windows[name] = str(len(windows))
                            row["window_id"] = windows[name]
                        writer.writerow(row)
        yield inputs, inverse


def restore_predictions(native_dir, dest_dir, inverse):
    """Return each component's three forecast files with original caller row IDs."""
    for task, fields in FIELDS.items():
        source = native_dir / f"submission_{task}.csv"
        target = dest_dir / source.name
        mapping = inverse["a" if task == "a" else "b"]
        if not mapping:
            os.replace(source, target)
            continue
        rows = csv_rows(source, fields)
        if {row["row_id"] for row in rows} != mapping.keys() or len(rows) != len(mapping):
            raise ValueError(f"Invalid surrogate prediction IDs in {source}")
        with target.open("w", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                row["row_id"] = mapping[row["row_id"]]
                writer.writerow(row)
