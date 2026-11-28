"""Inspect organizer inputs without importing the prediction pipeline."""
import csv
import io
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REQUIRED = ("meter_readings.csv", "trip_log.csv", "shedding_log.csv", "weather.csv",
            "station_supply.csv", "task_a_rows.csv", "task_b_rows.csv")
STATIC = ("feeders.csv", "calendar.csv")
SAMPLES = tuple(f"sample_submission_{task}.csv" for task in "abc")
HEADERS = {
    "meter_readings.csv": "window_id feeder_id ts load voltage_kv",
    "trip_log.csv": "window_id feeder_id trip_time restored_time cause",
    "shedding_log.csv": "window_id feeder_id date start_time end_time",
    "weather.csv": "window_id ts_local temp_c humidity wind_kmh rain_mm cloud_pct source",
    "task_a_rows.csv": "row_id window_id feeder_id date block complaints_24h",
    "task_b_rows.csv": "row_id window_id feeder_id date hour",
    "station_supply.csv": "window_id grid_station date hour available_mw",
    "feeders.csv": "feeder_id grid_station category critical capacity_mw transformer_age_years loss_band priority_weight commissioned",
    "calendar.csv": "date is_holiday ramadan",
}


@dataclass(frozen=True)
class PreparedInput:
    test: Path
    static: Path
    static_source: str


def default_folder():
    configured = os.environ.get("FEEDER24_TEST_DIR")
    if configured:
        return configured
    possible = [ROOT / "data/test", ROOT / "Start/data/test"]
    if ROOT.parent.name == ".worktrees":
        possible.append(ROOT.parent.parent / "Start/data/test")
    return next((str(p) for p in possible if (p / REQUIRED[0]).is_file()), "")


def local_input(text):
    if not text or not str(text).strip():
        raise ValueError("Choose a local organizer folder.")
    folder = Path(text).expanduser()
    if (folder / "test/task_a_rows.csv").is_file():
        folder = folder / "test"
    if not folder.is_dir():
        raise ValueError(f"Folder does not exist: {folder}")
    _required([name for name in REQUIRED if (folder / name).is_file()])
    return folder


def _required(names):
    missing = [name for name in REQUIRED if name not in names]
    if missing:
        raise ValueError("Missing organizer files: " + ", ".join(missing))


def _static_folder(candidates, exists):
    for base in candidates:
        present = [name for name in STATIC if exists(base / name)]
        if present:
            missing = set(STATIC) - set(present)
            if missing:
                raise ValueError(f"Static tables in {base} must be supplied together. Missing " +
                                 ", ".join(sorted(missing)) + ".")
            return base
    return None


def _local_layout(source):
    test = local_input(source)
    static = _static_folder((test, test.parent), Path.is_file)
    if static is not None:
        return PreparedInput(test, static, "provided")
    if not all((MODEL_DIR / n).is_file() for n in STATIC):
        raise ValueError("The feeder catalog and calendar are missing from the input and the bundled model.")
    return PreparedInput(test, MODEL_DIR, "bundled")


@dataclass(frozen=True)
class _ZipMember:
    archive: ZipFile
    entry: object

    def open(self, mode):
        return self.archive.open(self.entry)


@contextmanager
def _archive_files(source):
    if source is None:
        raise ValueError("Select an organizer ZIP file.")
    if isinstance(source, (bytes, bytearray, memoryview)):
        source = io.BytesIO(source)
    if hasattr(source, "seek"):
        source.seek(0)
    try:
        with ZipFile(source) as archive:
            members = {}
            for entry in archive.infolist():
                path = PurePosixPath(entry.filename)
                if entry.is_dir() or path.is_absolute() or ".." in path.parts or "__MACOSX" in path.parts:
                    continue
                if path.name in (*REQUIRED, *SAMPLES, *STATIC):
                    if path in members:
                        raise ValueError(f"Duplicate file in organizer ZIP: {path}")
                    members[path] = _ZipMember(archive, entry)
            folders = [p.parent for p in members if p.name == "task_a_rows.csv"]
            if len(folders) != 1:
                raise ValueError("Select a ZIP containing exactly one organizer test folder with task_a_rows.csv.")
            folder = folders[0]
            files = {n: members[folder / n] for n in (*REQUIRED, *SAMPLES) if folder / n in members}
            _required(files)
            catalog = _static_folder((folder, folder.parent), members.__contains__)
            if catalog is None:
                if not all((MODEL_DIR / n).is_file() for n in STATIC):
                    raise ValueError("The feeder catalog and calendar are missing from the ZIP and the bundled model.")
                files.update({n: MODEL_DIR / n for n in STATIC})
            else:
                files.update({n: members[catalog / n] for n in STATIC})
            yield files, "provided" if catalog is not None else "bundled"
    except BadZipFile as exc:
        raise ValueError("Unreadable organizer ZIP. Select a complete ZIP archive.") from exc
    finally:
        if hasattr(source, "seek"):
            source.seek(0)


def archive_input(source, destination):
    destination = Path(destination)
    test = destination / "test"
    test.mkdir(parents=True)
    with _archive_files(source) as (files, static_source):
        for name, member in files.items():
            if name in STATIC and static_source == "bundled":
                continue
            target = (destination if name in STATIC else test) / name
            with member.open("rb") as reader, target.open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=256 * 1024)
    return test


@contextmanager
def prepare_input(mode, source):
    """Provide real filesystem paths for inference and scoring for the duration of a run."""
    if mode == "Local folder":
        yield _local_layout(source)
        return
    with tempfile.TemporaryDirectory(prefix="feeder24-input-") as folder:
        test = archive_input(source, folder)
        yield _local_layout(test)


def _local_files(prepared):
    files = {n: prepared.test / n for n in (*REQUIRED, *SAMPLES) if (prepared.test / n).is_file()}
    files.update({n: prepared.static / n for n in STATIC})
    return files


def _rows(files, name):
    with files[name].open("rb") as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text:
        try:
            reader = csv.DictReader(text, strict=True)
            header = reader.fieldnames or []
            missing = set(HEADERS.get(name, "row_id").split()) - set(header)
            if missing:
                raise ValueError(f"{name} is missing columns: " + ", ".join(sorted(missing)))
            if len(header) != len(set(header)):
                raise ValueError(f"{name} has duplicate column headers.")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{name} line {reader.line_num} has a different number of fields than its header.")
                yield row
        except (UnicodeError, csv.Error) as exc:
            raise ValueError(f"{name} must be a readable UTF-8 CSV: {exc}") from exc


def _value(row, field, name):
    raw = row[field]
    if not raw.strip():
        raise ValueError(f"{name} has an empty {field}.")
    return raw


def _number(row, field, name, *, positive=False):
    try:
        value = float(row[field])
        if not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError
        return value
    except ValueError as exc:
        raise ValueError(f"{name} has an invalid {field}: {row[field]!r}.") from exc


def _integer(row, field, name, maximum):
    try:
        number = int(row[field])
        if not 0 <= number <= maximum:
            raise ValueError
        return number
    except ValueError as exc:
        raise ValueError(f"{name} requires {field} between 0 and {maximum}: {row[field]!r}.") from exc


def _day(row, field, name):
    try:
        return date.fromisoformat(row[field]).isoformat()
    except ValueError as exc:
        raise ValueError(f"{name} has an invalid {field}: {row[field]!r}. Expected YYYY-MM-DD.") from exc


def _catalog(files):
    fleet = {}
    for row in _rows(files, "feeders.csv"):
        f = _value(row, "feeder_id", "feeders.csv")
        if f in fleet:
            raise ValueError(f"feeders.csv repeats feeder_id {f!r}.")
        fleet[f] = _value(row, "grid_station", "feeders.csv")
        _value(row, "category", "feeders.csv")
        _value(row, "loss_band", "feeders.csv")
        _integer(row, "critical", "feeders.csv", 1)
        _number(row, "capacity_mw", "feeders.csv", positive=True)
        _number(row, "priority_weight", "feeders.csv")
        _number(row, "transformer_age_years", "feeders.csv")
        _day(row, "commissioned", "feeders.csv")
    if not fleet:
        raise ValueError("feeders.csv has no feeders.")
    days = set()
    for row in _rows(files, "calendar.csv"):
        day = _day(row, "date", "calendar.csv")
        if day in days:
            raise ValueError(f"calendar.csv repeats date {day}.")
        days.add(day)
        for flag in ("is_holiday", "ramadan"):
            _integer(row, flag, "calendar.csv", 1)
    if not days:
        raise ValueError("calendar.csv has no dates.")
    return fleet


def _task(files, task, fleet, dates):
    name = f"task_{task}_rows.csv"
    field, maximum = ("block", 3) if task == "a" else ("hour", 23)
    row_ids, slots = set(), defaultdict(set)
    for r in _rows(files, name):
        rid, window, feeder = (_value(r, k, name) for k in ("row_id", "window_id", "feeder_id"))
        if rid in row_ids:
            raise ValueError(f"{name} repeats row_id {rid!r}.")
        row_ids.add(rid)
        if feeder not in fleet:
            raise ValueError(f"{name} uses feeder {feeder!r}, which is missing from feeders.csv.")
        day = _day(r, "date", name)
        if dates.setdefault(window, day) != day:
            raise ValueError(f"Window {window!r} has conflicting target dates in {name}.")
        if task == "a" and r["complaints_24h"].strip():
            _number(r, "complaints_24h", name)
        slot = _integer(r, field, name, maximum)
        if slot in slots[window, feeder]:
            raise ValueError(f"{name} repeats {field} {slot} for window {window!r}, feeder {feeder!r}.")
        slots[window, feeder].add(slot)
    if not row_ids:
        raise ValueError(f"{name} has no target rows.")
    return row_ids, slots


def _profiles(files, dates, hourly, fleet):
    needed = {(w, fleet[f]) for w, f in hourly}
    profiles = defaultdict(dict)
    name = "station_supply.csv"
    for r in _rows(files, name):
        w, station = (_value(r, k, name) for k in ("window_id", "grid_station"))
        if (w, station) not in needed:
            continue
        if _day(r, "date", name) != dates[w]:
            raise ValueError(f"{name} has the wrong target date for window {w!r}, station {station!r}.")
        hour = _integer(r, "hour", name, 23)
        profile = profiles[w].setdefault(station, [None] * 24)
        if profile[hour] is not None:
            raise ValueError(f"{name} repeats hour {hour} for window {w!r}, station {station!r}.")
        profile[hour] = _number(r, "available_mw", name)
    for w, station in sorted(needed):
        if station not in profiles[w] or None in profiles[w][station]:
            raise ValueError(f"{name} needs all 24 hourly budgets for window {w!r}, station {station!r}.")
    return dict(profiles)


def _inspect(files, static_source):
    fleet = _catalog(files)
    dates = {}
    risk_ids, blocks = _task(files, "a", fleet, dates)
    demand_ids, hourly = _task(files, "b", fleet, dates)
    if blocks.keys() != hourly.keys():
        raise ValueError("Task A and Task B must identify the same window and feeder combinations.")
    for (window, feeder), hours in hourly.items():
        if len(hours) != 24:
            raise ValueError(f"task_b_rows.csv needs 24 hours for window {window!r}, feeder {feeder!r}.")
    for name, ids in zip(SAMPLES, (risk_ids, demand_ids, demand_ids)):
        if name in files:
            sample = Counter(_value(row, "row_id", name) for row in _rows(files, name))
            if sample.keys() != ids or any(n != 1 for n in sample.values()):
                raise ValueError(f"{name} must contain the corresponding query row_ids exactly once.")
    for name in ("meter_readings.csv", "shedding_log.csv", "trip_log.csv"):
        # Outage and meter histories may be empty; target tables supply the row counts.
        next(_rows(files, name), None)
    observed = set()
    for r in _rows(files, "weather.csv"):
        w = _value(r, "window_id", "weather.csv")
        try:
            datetime.fromisoformat(r["ts_local"])
        except ValueError as exc:
            raise ValueError(f"weather.csv has an invalid ts_local: {r['ts_local']!r}.") from exc
        if r["source"] == "observed":
            observed.add(w)
    absent = dates.keys() - observed
    if absent:
        raise ValueError("weather.csv needs observed weather for each target window. Missing: " +
                         ", ".join(sorted(absent)))
    profiles = _profiles(files, dates, hourly, fleet)
    feeders = {f for _, f in hourly}
    stations = sorted({fleet[f] for f in feeders})
    windows = [{"window_id": w, "date": dates[w]} for w in sorted(dates, key=lambda k: (dates[k], k))]
    return dict(windows=windows, stations=stations, feeder_count=len(feeders), station_count=len(stations),
                window_count=len(windows), task_a_rows=len(risk_ids), task_b_rows=len(demand_ids),
                supply_profiles=profiles, static_source=static_source)


def inspect_prepared(prepared):
    return _inspect(_local_files(prepared), prepared.static_source)


def inspect_input(mode, source):
    """Read preflight metadata directly from disk or compressed members, without extraction."""
    if mode == "Local folder":
        return inspect_prepared(_local_layout(source))
    with _archive_files(source) as (files, static_source):
        return _inspect(files, static_source)


def scoring_inputs(prepared):
    return {name: ((prepared.static if name == "feeders" else prepared.test) /
                   f"{name}.csv").read_bytes()
            for name in ("task_a_rows", "task_b_rows", "feeders", "station_supply")}
