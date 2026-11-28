"""Run saved models on a fresh test folder and write the control-room report."""

import csv
import hashlib
import os
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np

from .challengers import blend_demand, demand_features, trip_features
from .demand import base_forecast, corrected, recent_corrections
from .inputs import feeder_values, test_windows
from .planner import refined_plan, replay, station_spec
from .upgrades.pipeline import forecast_and_plan, static_root
from .upgrades.risk_upgrade import risk_threshold
from .portable import raw_predict
from .risk import logistic, predict_risk, risk_features
from .training import load_model


REFINED_MODEL_SHA256 = "e99d96de0a66bbbf9980bf95d9705b28b2de640fbbb79d448c88b8084d032e7b"


HEADERS = {"a": ("row_id", "trip_prob", "trip_flag"),
           "b": ("row_id", "demand_mw"), "c": ("row_id", "shed")}


def checked_grid(entries, dimension, count, index):
    slots = set()
    active = set()
    for row in entries:
        feeder = row["feeder_id"]
        if feeder not in index:
            raise ValueError(f"Model has no metadata for feeder {feeder}")
        slot = int(row[dimension])
        if not 0 <= slot < count or (feeder, slot) in slots:
            raise ValueError(f"Invalid or duplicate {dimension} {slot} for {feeder}")
        slots.add((feeder, slot))
        active.add(feeder)
    if len(slots) != count * len(active):
        raise ValueError(f"Each target feeder requires {count} distinct {dimension} values")
    return active


def supply_by_station(entries):
    supply = {}
    for row in entries:
        name, hour = row["grid_station"], int(row["hour"])
        values = supply.setdefault(name, np.full(24, np.nan))
        mw = float(row["available_mw"])
        if not 0 <= hour < 24 or np.isfinite(values[hour]) or not np.isfinite(mw) or mw < 0:
            raise ValueError(f"Invalid or duplicate supply for {name} hour {hour}")
        values[hour] = mw
    return supply


def station_report(station, day, window, names, demand, budget, shed, risk, cutoff,
                   critical, weight, planning_demand=None):
    _, _, served = replay(demand if planning_demand is None else planning_demand, budget, critical, weight, shed)
    lines = [f"{station} | {day} PKT | window {window}", "",
             "Hourly demand (MW). Online includes pickup after scheduled outages.",
             "Hour " + "".join(f"{f:>6}" for f in names) + "   Total  Supply  Online  Shed feeders"]
    if planning_demand is not None:
        lines.insert(3, "Online draw uses the station planner's separately validated demand forecast.")
    for h in range(24):
        off = ", ".join(names[i] for i in np.flatnonzero(shed[h])) or "-"
        lines.append(f"{h:02d}   " + "".join(f"{x:6.2f}" for x in demand[h]) +
                     f"  {demand[h].sum():6.2f}  {budget[h]:6.2f}  {served[h]:6.2f}  {off}")
    lines.extend(["", f"Unplanned trip probability. * marks a probability at or above {cutoff:.1%}.",
                  "Feeder       00–06    06–12    12–18    18–24"])
    for f, name in enumerate(names):
        cells = [f"{p:6.1%}{'*' if p >= cutoff else ' '}" for p in risk[:, f]]
        lines.append((f"{name:<10} " + "  ".join(cells)).rstrip())
    return "\n".join(lines) + "\n"


def publish(out, predictions, report):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        files = []
        for task, header in HEADERS.items():
            path = stage / f"submission_{task}.csv"
            with path.open("w", encoding="utf-8", newline="") as sink:
                writer = csv.writer(sink, lineterminator="\n")
                writer.writerow(header)
                writer.writerows(row[1:] for row in sorted(predictions[task], key=lambda r: r[0]))
            files.append(path)
        bundle = stage / "predictions.zip"
        with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                entry = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
                archive.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        summary = stage / "station_report.txt"
        summary.write_text(report, encoding="utf-8")
        for path in [*files, summary, bundle]:
            os.replace(path, out / path.name)


def predict(folder, model, out, station=None, date=None, window=None):
    start = perf_counter()
    meta, coeff, curves = load_model(model)
    catalog, errors = meta["catalog"], meta["errors"]
    refined = hashlib.sha256(Path(model).read_bytes()).hexdigest() == REFINED_MODEL_SHA256
    if refined:
        static = static_root(folder)
        with (static/"calendar.csv").open(newline="", encoding="utf-8-sig") as src:
            catalog["calendar"].update({r["date"]:[int(r["is_holiday"]),int(r["ramadan"])]
                                        for r in csv.DictReader(src)})
    forests, recipe = meta.get("forests", {}), meta.get("recipe", {})
    names = feeder_values(catalog, "feeder_id", str)
    index = {name: i for i, name in enumerate(names)}
    stations = feeder_values(catalog, "grid_station", str)
    if station and station not in stations:
        raise ValueError(f"Unknown station {station}. Choose from {', '.join(sorted(set(stations)))}.")
    predictions = {task: [] for task in HEADERS}
    report, choices = None, []
    for key, target, data, groups in test_windows(folder, catalog):
        choices.append(f"{key} ({target})")
        a, b = groups["task_a_rows"], groups["task_b_rows"]
        active = checked_grid(b, "hour", 24, index)
        if checked_grid(a, "block", 4, index) != active:
            raise ValueError(f"Feeder lists differ between tasks in window {key}")
        budget = supply_by_station(groups["station_supply"])
        last = len(data.days) - 1
        base = base_forecast(data, catalog, coeff)
        shift = recent_corrections(data, base, [last])[0]
        demand = corrected(base[last], shift, meta["strength"])
        planning_demand = demand
        features = risk_features(data, catalog, base, curves, [last])
        components = recipe.get("components")
        if components:
            from .refinements import component_forecasts
            risk, demand = component_forecasts(data, catalog, base, curves, features, demand, meta)
        else:
            if "trip" in forests:
                risk_x = trip_features(data, catalog, curves, features, [last])
                risk = logistic(raw_predict(forests["trip"], risk_x))[0]
            else:
                risk = predict_risk(meta["risk"], features)[0]
            if "demand" in forests:
                ratios = raw_predict(forests["demand"], demand_features(data, catalog, [last]))[0]
                demand = blend_demand(demand, ratios, feeder_values(catalog, "capacity_mw"), recipe["blend"])
            planning_demand = demand
        if not refined:
            schedule = np.zeros_like(demand, dtype=np.int8)
        for st in sorted({stations[index[name]] for name in active}):
            members, critical, weight, spread, common, margin = station_spec(catalog, errors, st, target)
            if set(names[members]) != {name for name in active if stations[index[name]] == st}:
                raise ValueError(f"Window {key} has a partial feeder roster for {st}")
            if st not in budget or not np.all(np.isfinite(budget[st])):
                raise ValueError(f"Window {key} requires 24 hourly supply values for {st}")
            if not refined:
                if recipe.get("margin") is not None:
                    margin = recipe["margin"]
                chosen = refined_plan(planning_demand[:, members], budget[st], critical, weight, spread, common,
                                      margin, width=recipe.get("width", 36), sweeps=recipe.get("sweeps", 0))
                schedule[:, members] = chosen
            if (report is None and (station is None or station == st)
                    and (date is None or str(target) == date) and (window is None or window == key)):
                if refined:
                    report = (st,target,key,names[members],budget[st],critical,weight,a,b)
                else:
                    report = station_report(st, target, key, names[members], demand[:, members], budget[st],
                                            chosen, risk[:, members], meta["threshold"], critical, weight,
                                            planning_demand[:, members] if planning_demand is not demand else None)
        for row in a:
            p = round(float(risk[int(row["block"]), index[row["feeder_id"]]]), 8)
            predictions["a"].append((row["_order"], row["row_id"], f"{p:.8f}", int(p >= meta["threshold"])))
        for row in b:
            cell = int(row["hour"]), index[row["feeder_id"]]
            predictions["b"].append((row["_order"], row["row_id"], f"{demand[cell]:.6f}"))
            if not refined:
                predictions["c"].append((row["_order"], row["row_id"], int(schedule[cell])))

    if report is None:
        raise ValueError(f"No matching station and day. Choose from {', '.join(choices)}.")
    if refined:
        rows_a, rows_b = ([
            dict(zip(HEADERS[task], row[1:])) for row in predictions[task]
        ] for task in ("a", "b"))
        final_a, final_b, final_c = forecast_and_plan(folder, static, "codex", rows_a, rows_b)
        order_a = {str(row[1]): row[0] for row in predictions["a"]}
        order_b = {str(row[1]): row[0] for row in predictions["b"]}
        for task, values, order in (("a", final_a, order_a), ("b", final_b, order_b), ("c", final_c, order_b)):
            predictions[task] = [(order[str(r["row_id"])], *(r[f] for f in HEADERS[task])) for r in values]

        st,target,key,member_names,budget,critical,weight,a,b = report
        feeder_pos = {name:i for i,name in enumerate(member_names)}
        def station_matrix(entries, values, slot, field, n):
            result = np.empty((n,len(member_names)))
            lookup = {str(r["row_id"]):r[field] for r in values}
            for r in entries:
                if r["feeder_id"] in feeder_pos:
                    result[int(r[slot]),feeder_pos[r["feeder_id"]]] = lookup[str(r["row_id"])]
            return result
        report = station_report(st,target,key,member_names,
                                station_matrix(b,final_b,"hour","demand_mw",24),budget,
                                station_matrix(b,final_c,"hour","shed",24),
                                station_matrix(a,final_a,"block","trip_prob",4),
                                risk_threshold("codex"),critical,weight)
    publish(out, predictions, report)
    print(report)
    print(f"Wrote {len(predictions['a']):,} trip rows and {len(predictions['b']):,} hourly rows per file "
          f"for {len(choices)} window(s) in {perf_counter() - start:.2f} s. Files in {out}.")
