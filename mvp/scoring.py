"""Score completed AGY predictions against separate, explicitly supplied truth files."""
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score

from src.simulator import replay_station_day


A_QUERY = ("row_id", "window_id", "feeder_id", "date", "block")
B_QUERY = ("row_id", "window_id", "feeder_id", "date", "hour")
DIAGNOSTIC_LIMIT = 20


def _table(source, columns, label, exact=False, max_rows=None):
    if isinstance(source, (list, tuple)):
        rows = list(source)
        if any(not isinstance(row, Mapping) for row in rows):
            raise ValueError(f"{label} needs a list of CSV row mappings.")
        header = list(rows[0]) if rows else []
    else:
        try:
            if isinstance(source, (bytes, bytearray, memoryview)):
                stream = io.TextIOWrapper(io.BytesIO(source), encoding="utf-8-sig", newline="")
            elif isinstance(source, io.TextIOBase):
                stream = nullcontext(source)
            else:
                stream = Path(source).open(encoding="utf-8-sig", newline="")
            with stream as text:
                reader = csv.DictReader(text)
                header = reader.fieldnames or []
                rows = []
                for row in reader:
                    if max_rows is not None and len(rows) >= max_rows:
                        raise ValueError(f"{label} has more rows than the selected run.")
                    rows.append(row)
        except (UnicodeError, OSError, csv.Error, TypeError) as exc:
            raise ValueError(f"Cannot read {label} as UTF-8 CSV.") from exc
    if len(header) != len(set(header)) or not set(columns).issubset(header):
        raise ValueError(f"{label} must contain the columns {', '.join(columns)}.")
    if exact and set(header) != set(columns):
        raise ValueError(f"{label} expects exactly {', '.join(columns)}.")
    if not rows:
        raise ValueError(f"{label} is empty.")
    for row in rows:
        if None in row or any(row.get(key) is None or str(row[key]) == "" for key in columns):
            raise ValueError(f"{label} has a missing value or malformed row.")
    return rows


def _index(rows, name, label):
    indexed = {}
    for row in rows:
        key = str(row[name])
        if key in indexed:
            raise ValueError(f"Duplicate {name} {key!r} in {label}.")
        indexed[key] = row
    return indexed


def _number(value, label, maximum=None):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be numeric.") from exc
    if not math.isfinite(number) or number < 0 or (maximum is not None and number > maximum):
        raise ValueError(f"{label} is outside its valid range.")
    return number


def _integer(value, label, maximum):
    n = _number(value, label, maximum)
    if not n.is_integer():
        raise ValueError(f"{label} must be an integer from 0 to {maximum}.")
    return int(n)


def _same_ids(actual, expected, label):
    if actual.keys() != expected.keys():
        missing = len(expected.keys() - actual.keys())
        extra = len(actual.keys() - expected.keys())
        raise ValueError(f"{label} does not match the run's row IDs ({missing} missing, {extra} extra).")


def query_fingerprint(a_rows, b_rows):
    """Bind labels to dated feeder queries. Supply can vary in a replay scenario."""
    records = []
    for task, rows, fields in (("a", a_rows, A_QUERY), ("b", b_rows, B_QUERY)):
        records.extend((task, *(str(row[key]) for key in fields)) for row in rows)
    blob = json.dumps(sorted(records), ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(blob).hexdigest()


def _answers(source, a_rows, b_rows):
    if isinstance(source, (bytes, bytearray, memoryview)):
        source = io.BytesIO(source)
    try:
        with ZipFile(source) as archive:
            files = {}
            for entry in archive.infolist():
                basename = PurePosixPath(entry.filename).name
                if basename in {"task_a_truth.csv", "task_b_truth.csv", "example_context.json"}:
                    if basename in files:
                        raise ValueError(f"The answer ZIP contains multiple copies of {basename}.")
                    files[basename] = entry
            for name in ("task_a_truth.csv", "task_b_truth.csv"):
                if name not in files:
                    raise ValueError(f"The answer ZIP must contain {name}.")
            if "example_context.json" in files:
                try:
                    context = json.loads(archive.read(files["example_context.json"]))
                except (ValueError, UnicodeError) as exc:
                    raise ValueError("Invalid example_context.json in the answer ZIP.") from exc
                if not isinstance(context, dict) or context.get("query_sha256") != query_fingerprint(a_rows, b_rows):
                    raise ValueError("These example answers belong to different input queries.")
            answers = []
            for task, field, count in (("a", "trip", len(a_rows)), ("b", "demand_mw", len(b_rows))):
                entry = files[f"task_{task}_truth.csv"]
                with archive.open(entry) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                    answers.append(_table(stream, ("row_id", field), f"Task {task.upper()} truth", True, count))
    except (BadZipFile, OSError, EOFError, RuntimeError, TypeError, AttributeError) as exc:
        raise ValueError("Cannot read the answer ZIP.") from exc
    return _index(answers[0], "row_id", "Task A truth"), _index(answers[1], "row_id", "Task B truth")


def _outputs(files, ids_a, ids_b):
    predictions = {}
    for task, fields, expected in (("a", ("trip_prob", "trip_flag"), ids_a),
                                   ("b", ("demand_mw",), ids_b), ("c", ("shed",), ids_b)):
        name = f"submission_{task}.csv"
        if name not in files:
            raise ValueError(f"Run the model first. Its outputs must include {name}.")
        indexed = _index(_table(files[name], ("row_id", *fields), name, True), "row_id", name)
        _same_ids(indexed, expected, name)
        predictions[task] = indexed
    return predictions


def _catalog(source):
    cols = ("feeder_id", "grid_station", "critical", "priority_weight")
    records = _index(_table(source, cols, "Feeder catalog"), "feeder_id", "Feeder catalog")
    return {key: (str(row["grid_station"]), _integer(row["critical"], "critical", 1),
                  _number(row["priority_weight"], "priority_weight")) for key, row in records.items()}


def _supply(source):
    fields = ("window_id", "date", "grid_station", "hour", "available_mw")
    groups = defaultdict(dict)
    for row in _table(source, fields, "Station supply"):
        station_day = tuple(str(row[key]) for key in fields[:3])
        hour = _integer(row["hour"], "supply hour", 23)
        if hour in groups[station_day]:
            raise ValueError(f"Duplicate station supply for {station_day}, hour {hour}.")
        groups[station_day][hour] = _number(row["available_mw"], "available_mw")
    return groups


def _trip_report(queries, truth, predictions, catalog):
    target, probability, flags, missed = [], [], [], []
    blocks_seen = set()
    all_placeholder = True
    for key, row in queries.items():
        feeder = str(row["feeder_id"])
        if feeder not in catalog:
            raise ValueError(f"Unknown feeder {feeder!r} in Task A.")
        block = _integer(row["block"], "block", 3)
        coordinate = (str(row["window_id"]), str(row["date"]), feeder, block)
        if coordinate in blocks_seen:
            raise ValueError(f"Duplicate Task A feeder block for {coordinate}.")
        blocks_seen.add(coordinate)
        actual = _integer(truth[key]["trip"], "trip", 1)
        p = _number(predictions[key]["trip_prob"], "trip_prob", 1)
        flag = _integer(predictions[key]["trip_flag"], "trip_flag", 1)
        target.append(actual)
        probability.append(p)
        flags.append(flag)
        all_placeholder &= p == .05 and flag == 0
        if actual and not flag:
            missed.append({"row_id": key, "window_id": str(row["window_id"]), "date": str(row["date"]),
                           "grid_station": catalog[feeder][0], "feeder_id": feeder, "block": block, "trip_prob": p})
    positive, flagged = sum(target), sum(flags)
    hits = sum(y * flag for y, flag in zip(target, flags))
    denom = positive + flagged
    summary = {"rows": len(target), "positive_blocks": positive, "flagged_blocks": flagged,
               "true_positives": hits, "false_positives": flagged - hits, "false_negatives": positive - hits,
               "roc_auc": float(roc_auc_score(target, probability)) if 0 < positive < len(target) else None,
               "f1": 2 * hits / denom if denom else 0.0}
    missed.sort(key=lambda row: (row["trip_prob"], row["row_id"]))
    return summary, missed[:DIAGNOSTIC_LIMIT], all_placeholder


def _hourly_report(queries, truth, demand, shed, catalog):
    groups = defaultdict(dict)
    diagnostics = []
    all_placeholder = True
    actual_values, errors = [], []
    for key, row in queries.items():
        feeder = str(row["feeder_id"])
        if feeder not in catalog:
            raise ValueError(f"Unknown feeder {feeder!r} in Task B.")
        window, date = str(row["window_id"]), str(row["date"])
        station = catalog[feeder][0]
        hour = _integer(row["hour"], "hour", 23)
        group = groups[window, date, station]
        if (feeder, hour) in group:
            raise ValueError(f"Duplicate Task B feeder-hour for {window}, {feeder}, hour {hour}.")
        actual = _number(truth[key]["demand_mw"], "true demand_mw")
        forecast = _number(demand[key]["demand_mw"], "forecast demand_mw")
        command = _integer(shed[key]["shed"], "shed", 1)
        group[feeder, hour] = (actual, command)
        error = forecast - actual
        actual_values.append(actual)
        errors.append(error)
        all_placeholder &= forecast == 3. and command == 0
        diagnostics.append({"row_id": key, "window_id": window, "date": date, "grid_station": station,
                            "feeder_id": feeder, "hour": hour, "actual_mw": actual, "forecast_mw": forecast,
                            "error_mw": error, "abs_error_mw": abs(error)})
    try:
        sse = math.fsum(e * e for e in errors)
        mean = math.fsum(actual_values) / len(actual_values)
        sst = math.fsum((y - mean) ** 2 for y in actual_values)
    except OverflowError as exc:
        raise ValueError("Demand values are too large to score.") from exc
    if not math.isfinite(sse) or not math.isfinite(sst):
        raise ValueError("Demand values are too large to score.")
    varies = min(actual_values) != max(actual_values) and sst > 0
    summary = {"rows": len(errors), "rmse_mw": math.sqrt(sse / len(errors)), "r2": 1 - sse / sst if varies else None}
    diagnostics.sort(key=lambda row: (-row["abs_error_mw"], row["row_id"]))
    return summary, diagnostics[:DIAGNOSTIC_LIMIT], groups, all_placeholder


def _dispatch_report(groups, catalog, supply):
    station_days = []
    for (window, date, station), values in sorted(groups.items()):
        feeders = sorted(key for key, (site, _, _) in catalog.items() if site == station)
        hours = range(24)
        available = supply.get((window, date, station), {})
        if set(available) != set(hours) or any((f, h) not in values for f in feeders for h in hours):
            raise ValueError(f"True replay requires every feeder and 24 hourly rows for {station} on {date}.")
        demand = np.array([[values[f, h][0] for h in hours] for f in feeders])
        plan = np.array([[values[f, h][1] for h in hours] for f in feeders])
        capacity = np.array([available[h] for h in hours])
        priority = np.array([catalog[f][2] for f in feeders])
        critical = np.array([catalog[f][1] for f in feeders])
        cost, info = replay_station_day(demand, capacity, priority, critical, plan)
        if not math.isfinite(cost):
            raise ValueError(f"Demand or priority values are too large to replay for {station} on {date}.")
        penalties = info["critical_penalty"] + info["daily_limit_penalty"] + info["consec_limit_penalty"]
        station_days.append({"window_id": window, "date": date, "grid_station": station, "cost": float(cost),
                             "overload_hours": int(info["overload_station_hours"]),
                             "shed_feeder_hours": int(info["total_shed_feeder_hours"]),
                             "critical_violations": int(info["critical_penalty"] / 30),
                             "daily_excess": int(info["daily_limit_penalty"] / 15),
                             "consecutive_excess": int(info["consec_limit_penalty"] / 15),
                             "planned_cost": float(info["unserved_cost"]), "breaker_cost": float(info["overload_cost"]),
                             "penalties": float(penalties)})
    totals = {key: sum(day[key] for day in station_days) for key in station_days[0]
              if key not in {"window_id", "date", "grid_station"}}
    return totals, station_days


def score_predictions(answer_zip, prediction_files, task_a_rows, task_b_rows, feeders, station_supply):
    """Score a finished run. CSVs may be bytes, paths or parsed rows with literal row IDs.

    answer_zip accepts bytes, a path or an open ZIP file-like object with task_a_truth.csv
    (row_id,trip) and task_b_truth.csv (row_id,demand_mw). An optional example_context.json
    binds bundled answers to dated feeder queries. prediction_files maps the three output
    filenames to CSV bytes. Returns task_a, task_b, task_c, up to 20 high_errors and
    missed_trips, and per-station-day replay details. Invalid inputs raise ValueError.
    """
    a_rows = _table(task_a_rows, A_QUERY, "Task A query")
    b_rows = _table(task_b_rows, B_QUERY, "Task B query")
    a, b = _index(a_rows, "row_id", "Task A query"), _index(b_rows, "row_id", "Task B query")
    truth_a, truth_b = _answers(answer_zip, a_rows, b_rows)
    _same_ids(truth_a, a, "Task A answers")
    _same_ids(truth_b, b, "Task B answers")
    predictions = _outputs(prediction_files, a, b)
    catalog = _catalog(feeders)
    ra, missed, sample_a = _trip_report(a, truth_a, predictions["a"], catalog)
    rb, errors, groups, sample_bc = _hourly_report(b, truth_b, predictions["b"], predictions["c"], catalog)
    if sample_a and sample_bc:
        raise ValueError("The three organizer sample templates are placeholders. Supply a completed model run.")
    rc, station_days = _dispatch_report(groups, catalog, _supply(station_supply))
    return {"task_a": ra, "task_b": rb, "task_c": rc, "high_errors": errors,
            "missed_trips": missed, "station_days": station_days}
