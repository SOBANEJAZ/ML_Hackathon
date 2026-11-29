"""Inspect and prepare organizer FEEDER-24 input folders and ZIP archives."""
from __future__ import annotations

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

from app_core.registry import REPO_ROOT

DEFAULT_STATIC_DIR = REPO_ROOT / "02_agy" / "models"
REQUIRED = (
    "meter_readings.csv",
    "trip_log.csv",
    "shedding_log.csv",
    "weather.csv",
    "station_supply.csv",
    "task_a_rows.csv",
    "task_b_rows.csv",
)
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


def default_folder() -> str:
    configured = os.environ.get("FEEDER24_TEST_DIR")
    if configured and (Path(configured) / REQUIRED[0]).is_file():
        return configured
    candidates = [
        REPO_ROOT / "data" / "test",
        REPO_ROOT / "Start" / "data" / "test",
    ]
    return next((str(p) for p in candidates if (p / REQUIRED[0]).is_file()), "")


def local_input(text: str) -> Path:
    if not text or not str(text).strip():
        raise ValueError("Choose a local organizer folder.")
    folder = Path(text).expanduser()
    if (folder / "test" / "task_a_rows.csv").is_file():
        folder = folder / "test"
    if not folder.is_dir():
        raise ValueError(f"Folder does not exist: {folder}")
    _required([name for name in REQUIRED if (folder / name).is_file()])
    return folder


def _required(names: list[str] | set[str]) -> None:
    missing = [name for name in REQUIRED if name not in names]
    if missing:
        raise ValueError("Missing organizer files: " + ", ".join(missing))


def _static_folder(candidates, exists):
    for base in candidates:
        present = [name for name in STATIC if exists(base / name)]
        if present:
            missing = set(STATIC) - set(present)
            if missing:
                raise ValueError(
                    f"Static tables in {base} must be supplied together. Missing "
                    + ", ".join(sorted(missing))
                    + "."
                )
            return base
    return None


def _zip_members(archive: ZipFile) -> dict[PurePosixPath, str]:
    members: dict[PurePosixPath, str] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe path in ZIP archive: {info.filename}")
        if any(part == "__MACOSX" or part.startswith(".") for part in path.parts):
            continue
        if path in members:
            raise ValueError(f"Duplicate path in ZIP archive: {path}")
        members[path] = info.filename
    return members


def _zip_layout(members: dict[PurePosixPath, str]):
    folders = [path.parent for path in members if path.name == "task_a_rows.csv"]
    if not folders:
        raise ValueError("ZIP archive does not contain task_a_rows.csv.")
    if len(folders) > 1:
        raise ValueError("ZIP archive contains multiple test folders. Upload one test dataset at a time.")
    test = folders[0]
    _required([path.name for path in members if path.parent == test])
    candidates = [test, test.parent] if test != PurePosixPath(".") else [test]
    static = _static_folder(candidates, lambda p: p in members)
    return test, static


def _rows(stream, name: str):
    reader = csv.DictReader(stream)
    expected = HEADERS.get(name, "").split()
    missing = [col for col in expected if col not in (reader.fieldnames or ())]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")
    return list(reader)


def _date(text: str) -> str:
    try:
        return date.fromisoformat(str(text).strip()[:10]).isoformat()
    except ValueError:
        try:
            return datetime.strptime(str(text).strip()[:10], "%d/%m/%Y").date().isoformat()
        except ValueError as exc:
            raise ValueError(f"Unrecognized date value: {text!r}") from exc


def _check_input_rows(rows: dict[str, list[dict]]) -> None:
    if not rows["task_a_rows.csv"] or not rows["task_b_rows.csv"] or not rows["station_supply.csv"]:
        raise ValueError("Input tables task_a_rows.csv, task_b_rows.csv, and station_supply.csv cannot be empty.")


def _preview(rows: dict[str, list[dict]], static_source: str) -> dict:
    _check_input_rows(rows)
    feeders = rows["feeders.csv"]
    task_a = rows["task_a_rows.csv"]
    task_b = rows["task_b_rows.csv"]
    supply = rows["station_supply.csv"]

    windows = sorted({(str(r["window_id"]), _date(r["date"])) for r in task_b}, key=lambda x: (x[1], x[0]))
    stations = sorted({str(r["grid_station"]) for r in supply})
    dates = sorted({_date(r["date"]) for r in task_b})
    critical_count = sum(1 for r in feeders if int(float(r["critical"])) == 1)

    by_hour: dict[int, list[float]] = defaultdict(list)
    station_totals: Counter = Counter()
    for r in supply:
        hr = int(float(r["hour"]))
        mw = float(r["available_mw"])
        if math.isfinite(mw):
            by_hour[hr].append(mw)
            station_totals[str(r["grid_station"])] += mw

    hourly_supply = [
        round(sum(by_hour[h]) / len(by_hour[h]), 2) if by_hour[h] else 0.0
        for h in range(24)
    ]

    return {
        "n_windows": len(windows),
        "windows": [{"window_id": w, "date": d} for w, d in windows],
        "date_start": dates[0],
        "date_end": dates[-1],
        "stations": stations,
        "n_stations": len(stations),
        "n_feeders": len(feeders),
        "n_critical": critical_count,
        "task_a_rows": len(task_a),
        "task_b_rows": len(task_b),
        "hourly_supply": hourly_supply,
        "peak_supply": max(hourly_supply) if hourly_supply else 0.0,
        "min_supply": min(hourly_supply) if hourly_supply else 0.0,
        "static_source": static_source,
    }


def _read_folder_preview(folder: Path) -> dict:
    static = _static_folder([folder, folder.parent], lambda p: p.is_file())
    static_source = str(static) if static else f"Bundled catalog ({DEFAULT_STATIC_DIR.relative_to(REPO_ROOT)})"
    static_dir = static or DEFAULT_STATIC_DIR
    rows = {}
    for name in ("task_a_rows.csv", "task_b_rows.csv", "station_supply.csv"):
        with (folder / name).open(encoding="utf-8-sig", newline="") as handle:
            rows[name] = _rows(handle, name)
    for name in STATIC:
        with (static_dir / name).open(encoding="utf-8-sig", newline="") as handle:
            rows[name] = _rows(handle, name)
    return _preview(rows, static_source)


def _read_zip_preview(data: bytes) -> dict:
    with ZipFile(io.BytesIO(data)) as archive:
        members = _zip_members(archive)
        test, static = _zip_layout(members)
        rows = {}
        for name in ("task_a_rows.csv", "task_b_rows.csv", "station_supply.csv"):
            with archive.open(members[test / name]) as raw:
                rows[name] = _rows(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""), name)
        if static is not None:
            static_source = "Supplied inside uploaded ZIP"
            for name in STATIC:
                with archive.open(members[static / name]) as raw:
                    rows[name] = _rows(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""), name)
        else:
            static_source = f"Bundled catalog ({DEFAULT_STATIC_DIR.relative_to(REPO_ROOT)})"
            for name in STATIC:
                with (DEFAULT_STATIC_DIR / name).open(encoding="utf-8-sig", newline="") as handle:
                    rows[name] = _rows(handle, name)
        return _preview(rows, static_source)


def inspect_input(*, folder: Path | str | None = None, archive_bytes: bytes | None = None) -> dict:
    if archive_bytes is not None:
        return _read_zip_preview(archive_bytes)
    if folder is not None:
        return _read_folder_preview(local_input(str(folder)))
    raise ValueError("Provide either a local folder or a ZIP archive.")


@contextmanager
def prepare_input(*, folder: Path | str | None = None, archive_bytes: bytes | None = None):
    """Materialize a clean (test/, static/) layout on disk for isolated subprocess inference."""
    with tempfile.TemporaryDirectory(prefix="feeder24-ui-in-") as tmp:
        root = Path(tmp)
        test_dir = root / "test"
        test_dir.mkdir(parents=True, exist_ok=True)
        static_dir = root

        if archive_bytes is not None:
            with ZipFile(io.BytesIO(archive_bytes)) as archive:
                members = _zip_members(archive)
                test, static = _zip_layout(members)
                for name in (*REQUIRED, *SAMPLES):
                    key = test / name
                    if key in members:
                        (test_dir / name).write_bytes(archive.read(members[key]))
                if static is not None:
                    static_source = "Supplied inside ZIP"
                    for name in STATIC:
                        (static_dir / name).write_bytes(archive.read(members[static / name]))
                else:
                    static_source = "Bundled catalog"
                    for name in STATIC:
                        shutil.copyfile(DEFAULT_STATIC_DIR / name, static_dir / name)
        elif folder is not None:
            src_test = local_input(str(folder))
            static = _static_folder([src_test, src_test.parent], lambda p: p.is_file())
            src_static = static or DEFAULT_STATIC_DIR
            static_source = str(static) if static else "Bundled catalog"
            for name in (*REQUIRED, *SAMPLES):
                src = src_test / name
                if src.is_file():
                    shutil.copyfile(src, test_dir / name)
            for name in STATIC:
                shutil.copyfile(src_static / name, static_dir / name)
        else:
            raise ValueError("Provide either a local folder or a ZIP archive.")

        yield PreparedInput(test=test_dir, static=static_dir, static_source=static_source)


def read_scoring_inputs(test_dir: Path, static_dir: Path) -> dict:
    """Snapshot query tables needed to score completed predictions against answer keys."""
    def _load(path: Path) -> list[dict]:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    return {
        "task_a_rows": _load(test_dir / "task_a_rows.csv"),
        "task_b_rows": _load(test_dir / "task_b_rows.csv"),
        "station_supply": _load(test_dir / "station_supply.csv"),
        "feeders": _load(static_dir / "feeders.csv"),
    }
