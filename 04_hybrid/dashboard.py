"""Generate a self-contained offline station view from Hybrid inference outputs."""
import csv
import html
import json
from pathlib import Path


def _static_root(test, explicit=None):
    for candidate in (explicit, Path(test), Path(test).parent):
        if candidate is not None:
            folder = Path(candidate)
            if all((folder / name).is_file() for name in ("calendar.csv", "feeders.csv")):
                return folder
    raise FileNotFoundError("feeders.csv and calendar.csv are required beside the test folder")


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        yield from csv.DictReader(source)


def _read_output(path):
    values = {}
    for row in _rows(path):
        key = row["row_id"]
        if key in values:
            raise ValueError(f"Duplicate row ID {key!r} in {Path(path).name}")
        values[key] = row
    return values


def station_days(test, output, static=None):
    """Join exported forecasts and commands to physical stations and hours."""
    test = Path(test)
    output = Path(output)
    catalog = {r["feeder_id"]: r for r in _rows(_static_root(test, static) / "feeders.csv")}
    trips, loads, commands = (_read_output(output / f"submission_{task}.csv") for task in "abc")
    stations = {}
    for row in _rows(test / "station_supply.csv"):
        key = (row["grid_station"], row["date"], row["window_id"])
        panel = stations.setdefault(key, {
            "station": key[0], "date": key[1], "window": key[2],
            "supply": [None] * 24, "feeders": {},
        })
        panel["supply"][int(row["hour"])] = float(row["available_mw"])

    for row in _rows(test / "task_b_rows.csv"):
        key = row["row_id"]
        feeder = row["feeder_id"]
        meta = catalog[feeder]
        panel = stations[meta["grid_station"], row["date"], row["window_id"]]
        f = panel["feeders"].setdefault(feeder, {
            "id": feeder, "critical": int(meta["critical"]), "demand": [None] * 24,
            "shed": [None] * 24, "risk": [None] * 4, "flag": [None] * 4,
        })
        h = int(row["hour"])
        f["demand"][h] = float(loads[key]["demand_mw"])
        f["shed"][h] = int(commands[key]["shed"])

    for row in _rows(test / "task_a_rows.csv"):
        feeder = row["feeder_id"]
        key = (catalog[feeder]["grid_station"], row["date"], row["window_id"])
        f = stations[key]["feeders"][feeder]
        block = int(row["block"])
        f["risk"][block] = float(trips[row["row_id"]]["trip_prob"])
        f["flag"][block] = int(trips[row["row_id"]]["trip_flag"])

    panels = []
    for key in sorted(stations):
        panel = stations[key]
        if not panel["feeders"]:
            continue
        panel["feeders"] = [panel["feeders"][name] for name in sorted(panel["feeders"])]
        panel["demand"] = [0.0] * 24
        panel["online"] = [0.0] * 24
        for f in panel["feeders"]:
            streak = 0
            for hour, (mw, shed) in enumerate(zip(f["demand"], f["shed"])):
                panel["demand"][hour] += mw
                if shed and not f["critical"]:
                    streak += 1
                else:
                    panel["online"][hour] += mw * (1.0 + 0.12 * min(3, streak))
                    streak = 0
        panels.append(panel)
    if not panels:
        raise ValueError("No complete station days in the selected folder")
    return panels


def write_view(test, output, source_label=None, static=None):
    """Write a standalone station dashboard HTML file beside the CSV outputs."""
    test = Path(test)
    output = Path(output)
    panels = station_days(test, output, static=static)
    payload = json.dumps(panels, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    template = Path(__file__).with_name("station_view.html").read_text(encoding="utf-8")
    if source_label is None:
        selected = test.resolve()
        source_label = f"{selected.parent.name}/{selected.name}"
    target = output / "dashboard.html"
    page = template.replace("{{INPUT_SOURCE}}", html.escape(source_label))
    target.write_text(page.replace("{{STATION_DATA}}", payload), encoding="utf-8")
    return target
