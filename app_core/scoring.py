"""Competition-rule evaluator for Task A (trip risk), Task B (demand), and Task C (dispatch replay)."""
from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score


def replay_station_day(
    demand_fh: np.ndarray,
    available_h: np.ndarray,
    priority_f: np.ndarray,
    critical_f: np.ndarray,
    shed_fh: np.ndarray,
) -> tuple[float, dict[str, float | int]]:
    """Exact 6-rule FEEDER-24 station-day replay simulator."""
    n_f, n_h = demand_fh.shape
    if n_h != 24:
        raise ValueError(f"Expected 24 hourly columns, got {n_h}")
    shed = np.asarray(shed_fh, dtype=np.int8)
    crit = np.asarray(critical_f, dtype=np.int8)

    crit_violations = (shed == 1) & (crit[:, None] == 1)
    critical_penalty = float(np.sum(crit_violations) * 30.0)
    eff_shed = np.where(crit[:, None] == 1, 0, shed).astype(np.int8)

    daily_off = np.sum(eff_shed, axis=1)
    daily_penalty = float(np.sum(np.maximum(daily_off - 6, 0)) * 15.0)

    k_shed = np.zeros(n_f, dtype=np.int16)
    consec_day_shed = np.zeros(n_f, dtype=np.int16)
    unserved_cost = 0.0
    overload_cost = 0.0
    consec_penalty = 0.0
    overload_hours = 0

    for h in range(n_h):
        s_h = eff_shed[:, h]
        d_h = demand_fh[:, h]
        consec_day_shed = np.where(s_h == 1, consec_day_shed + 1, 0)
        consec_penalty += float(np.sum(consec_day_shed > 2) * 15.0)

        pickup_mult = np.where((s_h == 0) & (k_shed > 0), 1.0 + 0.12 * np.minimum(k_shed, 3), 1.0)
        eff_load = np.where(s_h == 0, d_h * pickup_mult, 0.0)

        if float(np.sum(eff_load)) > float(available_h[h]):
            overload_hours += 1
            overload_cost += float(np.sum(d_h * priority_f))
        else:
            unserved_cost += float(np.sum(np.where(s_h == 1, d_h * priority_f, 0.0)))

        k_shed = np.where(s_h == 1, k_shed + 1, 0)

    total = unserved_cost + overload_cost + critical_penalty + daily_penalty + consec_penalty
    return total, {
        "total_cost": total,
        "unserved_cost": unserved_cost,
        "overload_cost": overload_cost,
        "critical_penalty": critical_penalty,
        "daily_limit_penalty": daily_penalty,
        "consec_limit_penalty": consec_penalty,
        "overload_station_hours": overload_hours,
        "critical_violations": int(np.sum(crit_violations)),
        "total_shed_feeder_hours": int(np.sum(eff_shed)),
    }


def _read_csv_bytes(raw: bytes, required: tuple[str, ...], label: str) -> list[dict]:
    stream = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="")
    reader = csv.DictReader(stream)
    header = tuple(reader.fieldnames or ())
    missing = [col for col in required if col not in header]
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")
    return list(reader)


def _extract_answer_tables(answer_source: bytes | Path) -> tuple[list[dict], list[dict]]:
    raw = answer_source.read_bytes() if isinstance(answer_source, Path) else bytes(answer_source)
    try:
        with ZipFile(io.BytesIO(raw)) as archive:
            lookup = {}
            for info in archive.infolist():
                if info.is_dir():
                    continue
                p = PurePosixPath(info.filename.replace("\\", "/"))
                if any(part == "__MACOSX" or part.startswith(".") for part in p.parts):
                    continue
                lookup[p.name] = info.filename
            if "task_a_truth.csv" not in lookup or "task_b_truth.csv" not in lookup:
                raise ValueError("Answer key ZIP must contain task_a_truth.csv and task_b_truth.csv.")
            truth_a = _read_csv_bytes(
                archive.read(lookup["task_a_truth.csv"]), ("row_id", "trip"), "task_a_truth.csv"
            )
            truth_b = _read_csv_bytes(
                archive.read(lookup["task_b_truth.csv"]), ("row_id", "demand_mw"), "task_b_truth.csv"
            )
            return truth_a, truth_b
    except BadZipFile as exc:
        raise ValueError("Answer key must be a valid ZIP containing task_a_truth.csv and task_b_truth.csv.") from exc


def score_predictions(
    answer_source: bytes | Path,
    prediction_files: Mapping[str, bytes],
    *,
    task_a_rows: list[dict],
    task_b_rows: list[dict],
    station_supply: list[dict],
    feeders: list[dict],
) -> dict:
    """Compute Task A, Task B, and Task C competition scores and error diagnostics."""
    truth_a_rows, truth_b_rows = _extract_answer_tables(answer_source)
    pred_a_rows = _read_csv_bytes(
        prediction_files["submission_a.csv"], ("row_id", "trip_prob", "trip_flag"), "submission_a.csv"
    )
    pred_b_rows = _read_csv_bytes(
        prediction_files["submission_b.csv"], ("row_id", "demand_mw"), "submission_b.csv"
    )
    pred_c_rows = _read_csv_bytes(
        prediction_files["submission_c.csv"], ("row_id", "shed"), "submission_c.csv"
    )

    # Task A
    ta_query = {str(r["row_id"]): r for r in task_a_rows}
    ta_truth = {str(r["row_id"]): int(float(r["trip"])) for r in truth_a_rows}
    ta_pred = {str(r["row_id"]): r for r in pred_a_rows}
    if ta_truth.keys() != ta_query.keys() or ta_pred.keys() != ta_query.keys():
        raise ValueError("Task A row IDs do not match the supplied answer key.")

    y_true = np.array([ta_truth[k] for k in ta_query], dtype=int)
    y_prob = np.array([float(ta_pred[k]["trip_prob"]) for k in ta_query], dtype=float)
    y_flag = np.array([int(float(ta_pred[k]["trip_flag"])) for k in ta_query], dtype=int)

    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    tp = int(np.sum((y_true == 1) & (y_flag == 1)))
    fp = int(np.sum((y_true == 0) & (y_flag == 1)))
    fn = int(np.sum((y_true == 1) & (y_flag == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    missed_trips = []
    for k, q in ta_query.items():
        if ta_truth[k] == 1 and int(float(ta_pred[k]["trip_flag"])) == 0:
            missed_trips.append({
                "window_id": str(q["window_id"]),
                "date": str(q["date"])[:10],
                "feeder_id": str(q["feeder_id"]),
                "block": int(float(q["block"])),
                "trip_prob": round(float(ta_pred[k]["trip_prob"]), 4),
            })
    missed_trips.sort(key=lambda r: r["trip_prob"])

    # Task B
    tb_query = {str(r["row_id"]): r for r in task_b_rows}
    tb_truth = {str(r["row_id"]): float(r["demand_mw"]) for r in truth_b_rows}
    tb_pred = {str(r["row_id"]): float(r["demand_mw"]) for r in pred_b_rows}
    tc_pred = {str(r["row_id"]): int(float(r["shed"])) for r in pred_c_rows}
    if tb_truth.keys() != tb_query.keys() or tb_pred.keys() != tb_query.keys() or tc_pred.keys() != tb_query.keys():
        raise ValueError("Task B/C row IDs do not match the supplied answer key.")

    d_true = np.array([tb_truth[k] for k in tb_query], dtype=float)
    d_pred = np.array([tb_pred[k] for k in tb_query], dtype=float)
    err = d_pred - d_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((d_true - np.mean(d_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None

    worst_demand = []
    for k, q in tb_query.items():
        actual = tb_truth[k]
        pred = tb_pred[k]
        worst_demand.append({
            "window_id": str(q["window_id"]),
            "date": str(q["date"])[:10],
            "feeder_id": str(q["feeder_id"]),
            "hour": int(float(q["hour"])),
            "actual_mw": round(actual, 3),
            "pred_mw": round(pred, 3),
            "abs_err_mw": round(abs(pred - actual), 3),
        })
    worst_demand.sort(key=lambda r: r["abs_err_mw"], reverse=True)

    # Task C replay against TRUE demand
    feeder_meta = {
        str(r["feeder_id"]): {
            "grid_station": str(r["grid_station"]),
            "priority_weight": float(r["priority_weight"]),
            "critical": int(float(r["critical"])),
        }
        for r in feeders
    }
    supply_map: dict[tuple[str, str, str], np.ndarray] = {}
    for r in station_supply:
        key = (str(r["window_id"]), str(r["grid_station"]), str(r["date"])[:10])
        arr = supply_map.setdefault(key, np.zeros(24, dtype=float))
        arr[int(float(r["hour"]))] = float(r["available_mw"])

    grouped: dict[tuple[str, str, str], dict[str, dict[int, tuple[float, int]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for k, q in tb_query.items():
        fid = str(q["feeder_id"])
        gs = feeder_meta[fid]["grid_station"]
        key = (str(q["window_id"]), gs, str(q["date"])[:10])
        grouped[key][fid][int(float(q["hour"]))] = (tb_truth[k], tc_pred[k])

    totals = {
        "total_cost": 0.0,
        "unserved_cost": 0.0,
        "overload_cost": 0.0,
        "critical_penalty": 0.0,
        "daily_limit_penalty": 0.0,
        "consec_limit_penalty": 0.0,
        "overload_station_hours": 0,
        "critical_violations": 0,
        "total_shed_feeder_hours": 0,
    }
    all_on_cost = 0.0
    all_on_overload = 0

    for key, f_dict in sorted(grouped.items()):
        fids = sorted(f_dict)
        demand_fh = np.array([[f_dict[f][h][0] for h in range(24)] for f in fids], dtype=float)
        shed_fh = np.array([[f_dict[f][h][1] for h in range(24)] for f in fids], dtype=np.int8)
        prio_f = np.array([feeder_meta[f]["priority_weight"] for f in fids], dtype=float)
        crit_f = np.array([feeder_meta[f]["critical"] for f in fids], dtype=np.int8)
        avail_h = supply_map[key]

        _, bd = replay_station_day(demand_fh, avail_h, prio_f, crit_f, shed_fh)
        for col in totals:
            totals[col] += bd[col]

        _, base_bd = replay_station_day(demand_fh, avail_h, prio_f, crit_f, np.zeros_like(shed_fh))
        all_on_cost += base_bd["total_cost"]
        all_on_overload += base_bd["overload_station_hours"]

    savings_pct = (1.0 - totals["total_cost"] / all_on_cost) * 100.0 if all_on_cost > 0 else 0.0
    return {
        "task_a": {
            "roc_auc": roc_auc,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "positives": int(np.sum(y_true == 1)),
            "flagged": int(np.sum(y_flag == 1)),
            "rows": len(y_true),
            "missed_trips": missed_trips[:20],
        },
        "task_b": {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "rows": len(d_true),
            "worst_errors": worst_demand[:20],
        },
        "task_c": {
            **totals,
            "all_on_cost": all_on_cost,
            "all_on_overload_hours": all_on_overload,
            "savings_pct": savings_pct,
            "station_days": len(grouped),
        },
    }
