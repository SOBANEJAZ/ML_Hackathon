"""Select trip, demand and planning upgrades independently in rolling backtests."""

import fcntl
import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np

from .demand import base_forecast
from .evaluation import evaluate_plan, forecast_scores, trip_scores
from .inputs import catalog_from, feeder_values, training_data
from .optimization import experiment_id, fit_tree, hardware, month_split, pool_for, reference_fold, write_report
from .planner import calibrate_errors
from .portable import export_checked, raw_predict
from .refinements import adaptive_forecast, anchored_features, enriched_trip_features, event_features, event_targets, trip_candidate
from .risk import risk_features
from .training import choose_cut, load_model, save_model
from .verification import benchmark


DEVELOPMENT = ("2025-07", "2025-09", "2025-11")
CONFIRM = ("2026-01", "2026-04")
SUPPLY = (.95, 1., 1.05)
BASE = dict(method="baseline", depth=0, blend=0.)
TRIP = {"baseline": BASE, "stable-cut": dict(method="stable", depth=0, blend=0.)}
DEMAND = {"baseline": BASE}
for method in ("direct", "causes", "hourly"):
    for depth in (4, 6):
        for blend in (.5, 1.):
            TRIP[f"{method}-{depth}-{blend}"] = dict(method=method, depth=depth, blend=blend)
for method, depths, blends in (("adaptive", (0,), (.5, 1.)), ("anchor", (5, 7), (.35, .7, 1.))):
    for depth in depths:
        for blend in blends:
            DEMAND[f"{method}-{depth}-{blend}"] = dict(method=method, depth=depth, blend=blend)
PLAN = {
    "baseline": dict(width=36, sweeps=0, margin=None),
    "beam16": dict(width=16, sweeps=0, margin=None),
    "refine8": dict(width=8, sweeps=1, margin=None),
    "refine8-margin": dict(width=8, sweeps=1, margin=.025),
    "refine16": dict(width=16, sweeps=2, margin=.015),
}
OPTIONS = {"trip": TRIP, "demand": DEMAND, "plan": PLAN}


def stable_cut(p, truth):
    weeks = np.array_split(np.arange(len(truth)), 4)
    thresholds = [choose_cut(p[ix], truth[ix]) for ix in weeks if np.nansum(truth[ix]) > 0]
    return float(median([choose_cut(p, truth), *thresholds]))


def fitted_forest(task, depth, x, y, capacity, fit_days, cal, device):
    fit = pool_for(x, y, fit_days, capacity)
    tune = pool_for(x, y, cal, capacity)
    model = fit_tree(task, depth, device, fit, tune)
    return export_checked(model, x[cal]), int(model.tree_count_)


def fold_metrics(data, catalog, labels, month, options, anchored, device):
    fold, base, curves, original, legacy_p = reference_fold(data, catalog, labels, month)
    fit_end, cal, test = month_split(data.days, month)
    fit = np.arange(7, fit_end)
    selected = np.r_[cal, test]
    result = {"dates": fold.dates, "rounds": {}, "trip": {"baseline": fold.trip[0]}, "demand": {}, "plan": {}}
    probability = {}
    trip_models = {(TRIP[k]["method"], TRIP[k]["depth"]) for k in options["trip"] if TRIP[k]["depth"]}
    if trip_models:
        rich = enriched_trip_features(data, catalog, base, curves, original, range(test[-1] + 1))
        for method in sorted({m for m, _ in trip_models}):
            x = event_features(method, rich, data, catalog, base, range(test[-1] + 1))
            y = event_targets(method, data, labels)
            for _, depth in sorted(k for k in trip_models if k[0] == method):
                forest, rounds = fitted_forest("trip", depth, x, y, None, fit, cal, device)
                probability[method, depth] = trip_candidate(forest, x[selected], method)
                result["rounds"][f"{method}-{depth}"] = rounds
                print(f"{month} {method} trip classifier depth {depth}, {rounds} trees on {device}.", flush=True)
            del x
    for k in options["trip"]:
        c = TRIP[k]
        if k == "baseline":
            continue
        p = legacy_p if not c["depth"] else (1 - c["blend"]) * legacy_p + c["blend"] * probability[c["method"], c["depth"]]
        threshold = stable_cut(p[:len(cal)], labels[cal])
        result["trip"][k] = trip_scores(p[len(cal):], labels[test], threshold)

    forecasts = {}
    if any(DEMAND[k]["method"] == "adaptive" for k in options["demand"]):
        forecasts["adaptive", 0] = adaptive_forecast(data, base, selected)
    depths = sorted({DEMAND[k]["depth"] for k in options["demand"] if DEMAND[k]["depth"]})
    if depths:
        x, anchor = anchored
        clean = data.clean_load().reshape(len(data.days), 24, -1)[:len(x)]
        residual_mw = clean - anchor * fold.capacity
        for depth in depths:
            forest, rounds = fitted_forest("demand", depth, x, residual_mw, fold.capacity, fit, cal, device)
            ratio = np.clip(anchor[selected] + raw_predict(forest, x[selected]), .015, 2.5)
            forecasts["anchor", depth] = ratio * fold.capacity
            result["rounds"][f"anchor-{depth}"] = rounds
            print(f"{month} residual demand depth {depth}, {rounds} trees on {device}.", flush=True)
    for k in options["demand"]:
        c = DEMAND[k]
        prediction = fold.base
        if k != "baseline":
            prediction = (1 - c["blend"]) * prediction + c["blend"] * forecasts[c["method"], c["depth"]]
        result["demand"][k] = forecast_scores(fold.actual_eval, prediction[len(cal):], fold.cases)

    errors = calibrate_errors(fold.actual_cal, fold.base[:len(cal)], catalog)
    for k in options["plan"]:
        settings = PLAN[k]
        records = {}
        for factor in SUPPLY:
            cases = fold.cases if factor == 1 else [replace(c, supply=c.supply * factor) for c in fold.cases]
            records[str(factor)] = evaluate_plan(cases, fold.base[len(cal):], errors, **settings)
        result["plan"][k] = {"by_supply": records, "mean_cost": float(np.mean([s["plan_cost"] for s in records.values()]))}
        print(f"{month} replayed {k} on three supply levels.", flush=True)
    return result


def gains(task, record, key):
    b, c = record[task]["baseline"], record[task][key]
    if task == "trip":
        auc, f1 = c["auc"] / b["auc"] - 1, c["f1"] / b["f1"] - 1
        return (auc + f1) / 2, (auc, f1)
    if task == "demand":
        g = 1 - c["rmse_mw"] / b["rmse_mw"]
        return g, (g,)
    g = 1 - c["mean_cost"] / b["mean_cost"]
    standard = 1 - c["by_supply"]["1.0"]["plan_cost"] / b["by_supply"]["1.0"]["plan_cost"]
    return g, (standard,)


def qualifies(task, records, key, minimum_wins):
    scores = [gains(task, record, key) for record in records]
    primary = [s[0] for s in scores]
    secondary = np.mean([s[1] for s in scores], axis=0)
    return bool(np.mean(primary) > 0 and sum(g > 0 for g in primary) >= minimum_wins and np.all(secondary >= 0))


def choose_components(records):
    selected = {}
    for task, choices in OPTIONS.items():
        eligible = [k for k in choices if qualifies(task, records, k, 2)]
        selected[task] = max(eligible, key=lambda k: np.mean([gains(task, f, k)[0] for f in records])) if eligible else "baseline"
    return selected


def run_months(data, catalog, labels, months, options, out, device):
    need_anchor = any(DEMAND[k]["method"] == "anchor" for k in options["demand"])
    last = month_split(data.days, months[-1])[2][-1] + 1
    anchored = anchored_features(data, catalog, range(last)) if need_anchor else None
    records = {}
    for month in months:
        path = out / f"fold-{month}.json"
        if path.is_file():
            records[month] = json.loads(path.read_text())
            continue
        records[month] = fold_metrics(data, catalog, labels, month, options, anchored, device)
        write_report(path, records[month])
    return records


def confirmation_summary(records, picks):
    allowed = {task: key if qualifies(task, list(records.values()), key, len(records)) else "baseline"
               for task, key in picks.items()}
    metrics = {}
    for month, record in records.items():
        metrics[month] = {task: {"baseline": record[task]["baseline"], "candidate": record[task][picks[task]],
                                 "selected": record[task][allowed[task]], "candidate_gain": gains(task, record, picks[task])[0]}
                          for task in picks}
    return allowed, metrics


def deploy(data, catalog, labels, incumbent, keys, records, device, output):
    if all(key == "baseline" for key in keys.values()):
        shutil.copyfile(incumbent, output)
        return
    meta, coeff, curves = load_model(incumbent)
    trip, demand, schedule = TRIP[keys["trip"]].copy(), DEMAND[keys["demand"]], PLAN[keys["plan"]]
    cutoff = meta["threshold"] if keys["trip"] == "baseline" else float(median(
        r["trip"][keys["trip"]]["threshold"] for r in records))
    if trip["method"] == "stable":
        trip["method"] = "baseline"
    recipe = {"trip_depth": trip["depth"], "demand_depth": demand["depth"], "components": {"trip": trip, "demand": demand},
              "blend": demand["blend"], **schedule}
    forests = {}
    days = len(data.days)
    fit_days = np.arange(7, days)
    for task, c in (("trip", trip), ("demand", demand)):
        if not c["depth"]:
            continue
        capacity = None
        if task == "trip":
            base = base_forecast(data, catalog, coeff)
            old = risk_features(data, catalog, base, curves, range(days))
            rich = enriched_trip_features(data, catalog, base, curves, old, range(days))
            x = event_features(c["method"], rich, data, catalog, base, range(days))
            y = event_targets(c["method"], data, labels)
        else:
            x, anchor = anchored_features(data, catalog, range(days))
            capacity = feeder_values(catalog, "capacity_mw")
            y = data.clean_load().reshape(days, 24, -1) - anchor * capacity
        name = f"{c['method']}-{c['depth']}"
        rounds = int(median([r["rounds"][name] for r in records]))
        pool = pool_for(x, y, fit_days, capacity)
        model = fit_tree(task, c["depth"], device, pool, iterations=rounds)
        forests[task] = export_checked(model, x[-7:])
        print(f"Deployment refit {name} through {data.days[-1]}, {rounds} trees on {device}.", flush=True)
    legacy = None if trip["depth"] and trip["blend"] == 1 else meta["risk"]
    save_model(output, catalog, legacy, coeff, curves, meta["strength"], cutoff, meta["errors"], recipe, forests)


def card(frozen, confirm, timing, info):
    lines = ["# Independent component validation", "", f"CatBoost {info['catboost_version']} trained on "
             f"{info.get('nvidia_smi', info['task_type'])}. Development used July, September and November 2025. "
             "January and April 2026 supplied the two forward comparisons. Each fold used the preceding "
             "28 days for calibration and earlier dates for fitting.", "",
             "| Task | Frozen candidate | Deployed choice |", "| --- | --- | --- |"]
    lines += [f"| {t} | {frozen['choices'][t]} | {confirm['deployed_choices'][t]} |" for t in OPTIONS]
    lines.extend(["", "| Month | Trip AUC / F1 | Feeder RMSE, MW | Standard replay cost | Observed station-hours |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for month, result in confirm["months"].items():
        for label in ("baseline", "selected"):
            actual = label if confirm["speed_passed"] else "baseline"
            a, b, c = (result[t][actual] for t in OPTIONS)
            c = c["by_supply"]["1.0"]
            lines.append(f"| {month} {label} | {a['auc']:.4f} / {a['f1']:.4f} | {b['rmse_mw']:.4f} | "
                         f"{c['plan_cost']:,.2f} | {c['complete_station_hours']}/{c['total_station_hours']} |")
    lines.extend(["", "Plans used the incumbent station-demand forecast and identical synthetic budgets across competitors. "
                  "Training history supplies observed weather. Deployment uses target-day forecast weather. "
                  "These are retrospective comparisons on organizer data. Hidden challenge labels remain private.", "",
                  f"Five paired full CPU inference runs took a median of {timing['baseline']['median_seconds']:.3f} s "
                  f"for the incumbent and {timing['selected']['median_seconds']:.3f} s for the selected implementation. "
                  f"The selected model occupies {timing['selected']['model_bytes']:,} bytes."])
    return "\n".join(lines) + "\n"


def refine(data_root, out, incumbent, device, reference_cli):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "feeder24.npz").resolve() == incumbent.resolve():
        raise ValueError("Use a different output directory from the incumbent")
    with (out / ".selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = experiment_id(data_root, incumbent, device)
        identity_path = out / "experiment.json"
        if identity_path.exists() and json.loads(identity_path.read_text())["id"] != identity:
            raise ValueError("Experiment inputs or code changed. Use a new output directory.")
        write_report(identity_path, {"id": identity})
        info = hardware(device)
        write_report(out / "hardware.json", info)
        catalog = catalog_from(data_root)
        data, labels = training_data(data_root, catalog)
        dev = run_months(data, catalog, labels, DEVELOPMENT, OPTIONS, out, device)
        write_report(out / "development.json", dev)
        freeze_path = out / "frozen.json"
        if freeze_path.exists():
            frozen = json.loads(freeze_path.read_text())
        else:
            frozen = {"experiment": "components", "choices": choose_components(list(dev.values())),
                      "development_months": DEVELOPMENT, "confirmation_months": CONFIRM, "supply_multipliers": SUPPLY,
                      "candidates": OPTIONS, "experiment_id": identity}
            write_report(freeze_path, frozen)
        picks = frozen["choices"]
        print(f"Frozen components {picks}. Beginning confirmation.", flush=True)
        finalists = {t: list(dict.fromkeys(("baseline", k))) for t, k in picks.items()}
        validation = run_months(data, catalog, labels, CONFIRM, finalists, out, device)
        allowed, metrics = confirmation_summary(validation, picks)
        output = out / "feeder24.npz"
        deploy(data, catalog, labels, incumbent, allowed, [*dev.values(), *validation.values()], device, output)
        timing = benchmark(data_root / "test", incumbent, output, out, reference_cli)
        speed_passed = timing["selected"]["median_seconds"] <= timing["baseline"]["median_seconds"]
        deployed = allowed.copy()
        if not speed_passed and any(k != "baseline" for k in allowed.values()):
            write_report(out / "challenger-benchmark.json", timing)
            os.replace(output, out / "accuracy-challenger.npz")
            shutil.copyfile(incumbent, output)
            deployed = {t: "baseline" for t in OPTIONS}
            timing = benchmark(data_root / "test", incumbent, output, out, reference_cli)
        confirm = {"frozen_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(), "months": metrics,
                   "accuracy_choices": allowed, "deployed_choices": deployed, "speed_passed": speed_passed,
                   "promoted": any(k != "baseline" for k in deployed.values())}
        write_report(out / "confirmation.json", confirm)
        write_report(out / "benchmark.json", timing)
        (out / "MODEL_CARD.md").write_text(card(frozen, confirm, timing, info), encoding="utf-8")
        print(f"Completed component comparison. Deployed {deployed}.", flush=True)
