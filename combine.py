"""Join frozen component predictions on organizer row IDs and combine them."""
import csv
import math
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

MODELS = ("agy", "codex", "retro")
FIELDS = {
    "a": ("row_id", "trip_prob", "trip_flag"),
    "b": ("row_id", "demand_mw"),
    "c": ("row_id", "shed"),
}


def csv_rows(path, expected=None):
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if expected and tuple(reader.fieldnames or ()) != expected:
            raise ValueError(f"Invalid columns in {path}: expected {expected}, got {reader.fieldnames}")
        return list(reader)


def query_ids(test, task):
    path = Path(test) / f"task_{task}_rows.csv"
    rows = csv_rows(path)
    ids = [row["row_id"] for row in rows]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Empty or duplicate query row IDs in {path}")
    return ids


def align(rows, ids, task, source):
    """Validate numeric domains and match opaque row IDs in the input's order."""
    fields = FIELDS[task]
    indexed = {}
    for raw in rows:
        identifier = str(raw["row_id"])
        if identifier in indexed:
            raise ValueError(f"{source}: duplicate row ID {identifier!r}")
        record = {"row_id": identifier}
        for field in fields[1:]:
            try:
                value = float(raw[field])
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"{source}: invalid {field} at {identifier!r}") from error
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{source}: invalid {field} at {identifier!r}")
            if field in {"shed", "trip_flag"}:
                if value not in {0., 1.}:
                    raise ValueError(f"{source}: nonbinary {field} at {identifier!r}")
                value = int(value)
            if field == "trip_prob" and value > 1:
                raise ValueError(f"{source}: probability exceeds one at {identifier!r}")
            record[field] = value
        indexed[identifier] = record
    if indexed.keys() != set(ids):
        raise ValueError(f"{source}: prediction row IDs differ from the test queries")
    return [indexed[identifier] for identifier in ids]


@contextmanager
def input_layout(test, static):
    """Expose explicit reference tables to components that read the query folder's parent."""
    test = Path(test).resolve(strict=True)
    static = Path(static).resolve(strict=True)
    names = ("feeders.csv", "calendar.csv")
    for name in names:
        if not (static / name).is_file():
            raise FileNotFoundError(static / name)
    if test.parent == static and all(not (test / name).exists() for name in names):
        yield test
        return
    with TemporaryDirectory(prefix="feeder24-input-") as directory:
        parent = Path(directory)
        query = parent / "test"
        query.mkdir()
        selected = [(static / name, parent / name) for name in names]
        selected.extend((path, query / path.name) for path in test.glob("*.csv") if path.name not in names)
        for source, target in selected:
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        yield query


def combine_from_folders(test, static, folders, out, *, dashboard=False, source_label=None):
    """Write A/B/C to out using three folders keyed by agy, codex and retro."""
    if __package__:
        from .risk import combine_risk
        from .power import combine_power
    else:
        from risk import combine_risk
        from power import combine_power

    if set(folders) != set(MODELS):
        raise ValueError(f"Expected exactly these component folders: {MODELS}")
    output = Path(out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with input_layout(test, static) as query:
        ids = {task: query_ids(query, task) for task in "ab"}
        native = {}
        for task in "ab":
            native[task] = {}
            for model in MODELS:
                path = Path(folders[model]) / f"submission_{task}.csv"
                native[task][model] = align(csv_rows(path, FIELDS[task]), ids[task], task, path)
        risk = combine_risk(query, native["a"])
        demand, shed = combine_power(query, Path(static).resolve(), native["b"])
        finals = (align(risk, ids["a"], "a", "hybrid risk"),
                  align(demand, ids["b"], "b", "hybrid demand"),
                  align(shed, ids["b"], "c", "hybrid shedding"))
        with TemporaryDirectory(dir=output) as checkout:
            stage = Path(checkout)
            for task, rows in zip("abc", finals):
                with (stage / f"submission_{task}.csv").open("w", newline="", encoding="utf-8") as target:
                    writer = csv.DictWriter(target, fieldnames=FIELDS[task], lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
            if dashboard:
                if __package__:
                    from .components.codex.src.dashboard import write_view
                else:
                    from components.codex.src.dashboard import write_view
                selected = Path(test).resolve()
                label = source_label or f"{selected.parent.name}/{selected.name}"
                write_view(query, stage, "Hybrid · " + label)
            for file in stage.iterdir():
                os.replace(file, output / file.name)
    return output
