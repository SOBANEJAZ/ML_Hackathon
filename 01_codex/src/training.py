"""Fit deployment artifacts and measure performance on unseen calendar dates."""

import json
import os
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from .demand import base_forecast, corrected, fit_demand, nanmedian, recent_corrections
from .evaluation import evaluate_plan, station_days
from .inputs import catalog_from, training_data
from .planner import calibrate_errors
from .risk import classification_scores, fit_risk, predict_risk, risk_features, voltage_curves


def demand_scores(actual, forecast):
    ok = np.isfinite(actual)
    measured, predicted = actual[ok], forecast[ok]
    error = measured - predicted
    return {"rows": int(ok.sum()), "rmse_mw": float(np.sqrt(np.mean(error ** 2))),
            "r2": float(1 - np.sum(error ** 2) / np.sum((measured - measured.mean()) ** 2))}


def choose_cut(p, y):
    ok = np.isfinite(y)
    p, y = p[ok], y[ok]
    best, threshold = -1, 0.1
    for t in np.arange(0.025, 0.66, 0.005):
        flag = p >= t
        f1 = 2 * y[flag].sum() / max(1, flag.sum() + y.sum())
        if f1 > best:
            best, threshold = f1, float(round(t, 3))
    return threshold


def validate_planner(catalog, errors, truth, predictions, days=None, reference=None):
    days = [date.max] * len(truth) if days is None else days
    cases = station_days(catalog, days, truth, predictions if reference is None else reference)
    result = evaluate_plan(cases, predictions, errors)
    for key in ("plan_cost", "no_shed_cost"):
        result[key] = round(result[key], 2)
    return {**result, "supply_fraction": [0.99, 0.89, 0.85, 0.80]}


def save_model(path, catalog, risk, coefficients, curves, strength, threshold, errors,
               recipe=None, forests=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"format": 1, "catalog": catalog, "risk": risk, "strength": strength,
            "threshold": threshold, "errors": errors}
    packed = {}
    if recipe is not None:
        meta.update(format=2, recipe=recipe)
        for task, forest in (forests or {}).items():
            for key, array in forest.items():
                packed[f"{task}_{key}"] = array
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            np.savez_compressed(f, metadata=np.array(json.dumps(meta, separators=(",", ":"))),
                                coefficients=coefficients, voltage=curves, **packed)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if meta.get("format") not in (1, 2):
            raise ValueError("Unsupported FEEDER-24 model format")
        if meta["format"] == 2:
            meta["forests"] = {}
            for task in ("trip", "demand"):
                if meta["recipe"][task + "_depth"]:
                    meta["forests"][task] = {key: data[f"{task}_{key}"] for key in
                                            ("columns", "borders", "starts", "leaves", "affine")}
        return meta, data["coefficients"], data["voltage"]


def train(data_root, model_path, validation_path):
    begin = perf_counter()
    catalog = catalog_from(data_root)
    data, labels = training_data(data_root, catalog)
    day_count = len(data.days)
    if day_count < 75:
        raise ValueError("Training requires at least 75 consecutive calendar days")
    evaluation_start = day_count - 30
    calibration_start = evaluation_start - 31
    cal = np.arange(calibration_start, evaluation_start)
    test = np.arange(evaluation_start, day_count)
    clean = data.clean_load().reshape(day_count, 24, -1)
    print(f"Loaded {day_count} days and {len(catalog['feeders'])} feeders. Fitting chronological validation models.", flush=True)
    coefficients = fit_demand(data, catalog, calibration_start)
    base = base_forecast(data, catalog, coefficients)
    idx = np.r_[cal, test]
    shifts = recent_corrections(data, base, idx)
    scores = {s: demand_scores(clean[cal], corrected(base[cal], shifts[:len(cal)], s))["rmse_mw"]
              for s in (0.0, 0.4, 0.7, 1.0)}
    strength = min(scores, key=scores.get)
    forecast = corrected(base[idx], shifts, strength)
    cal_pred, test_pred = forecast[:len(cal)], forecast[len(cal):]
    errors = calibrate_errors(clean[cal], cal_pred, catalog)
    curves = voltage_curves(data, catalog, calibration_start)
    features = risk_features(data, catalog, base, curves, range(day_count))
    risk = fit_risk(features[7:calibration_start], labels[7:calibration_start])
    cal_p = predict_risk(risk, features[cal])
    threshold = choose_cut(cal_p, labels[cal])
    test_p = predict_risk(risk, features[test])
    risk_scores = classification_scores(test_p, labels[test], threshold)
    regression = demand_scores(clean[test], test_pred)
    print(f"Holdout trip AUC {risk_scores['auc']:.4f}, F1 {risk_scores['f1']:.4f}, demand RMSE {regression['rmse_mw']:.4f} MW. Replaying schedules.", flush=True)
    naive = []
    for d in test:
        past = clean[d - 7:d]
        hourly = nanmedian(past, axis=0)
        fallback = nanmedian(past, axis=(0, 1))
        fallback = np.where(np.isfinite(fallback), fallback, base[d].mean(0))
        naive.append(np.where(np.isfinite(hourly), hourly, fallback))
    plan_check = validate_planner(catalog, errors, clean[test], test_pred, [data.days[i] for i in test])
    print("Refitting both models on all labeled dates.", flush=True)
    coefficients = fit_demand(data, catalog, day_count)
    curves = voltage_curves(data, catalog, day_count)
    base = base_forecast(data, catalog, coefficients)
    features = risk_features(data, catalog, base, curves, range(day_count))
    risk = fit_risk(features[7:], labels[7:])
    save_model(model_path, catalog, risk, coefficients, curves, strength, threshold, errors)
    report = {
        "training_start": data.days[0].isoformat(), "validation_fit_end": data.days[calibration_start - 1].isoformat(),
        "calibration": [data.days[cal[0]].isoformat(), data.days[cal[-1]].isoformat()],
        "evaluation": [data.days[test[0]].isoformat(), data.days[test[-1]].isoformat()],
        "deployment_fit_end": data.days[-1].isoformat(), "meter_audit": data.audit,
        "clean_meter_hours": int(np.isfinite(clean).sum()), "demand": regression,
        "seven_day_hour_median": demand_scores(clean[test], np.array(naive)),
        "trip": risk_scores, "classification_cutoff": threshold,
        "history_strength": strength, "calibration_demand_rmse": scores,
        "planner": plan_check, "errors": errors,
        "model_bytes": Path(model_path).stat().st_size,
        "training_seconds": round(perf_counter() - begin, 2),
    }
    path = Path(validation_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {model_path} and {path}.", flush=True)
