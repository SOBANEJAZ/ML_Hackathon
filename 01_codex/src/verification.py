"""Verify public CSVs and time complete CPU forecasts on the same machine."""

import csv
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .operation import HEADERS
from .training import load_model


def check_outputs(test, model, folder):
    meta, _, _ = load_model(model)
    protected = {f["feeder_id"] for f in meta["catalog"]["feeders"] if int(f["critical"])}
    counts = {}
    with zipfile.ZipFile(folder / "predictions.zip") as archive:
        names = [f"submission_{task}.csv" for task in HEADERS]
        if sorted(archive.namelist()) != names:
            raise ValueError("Prediction archive must contain the three submission CSVs")
        for task, name in zip(HEADERS, names):
            path = folder / name
            if archive.read(name) != path.read_bytes():
                raise ValueError(f"Archive differs from {name}")
            template = "task_a_rows" if task == "a" else "task_b_rows"
            with (test / (template + ".csv")).open(encoding="utf-8-sig", newline="") as f:
                expected = list(csv.DictReader(f))
            with path.open(newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != list(HEADERS[task]):
                    raise ValueError(f"Incorrect header in {name}")
                result = list(reader)
            ids = [row["row_id"] for row in result]
            if ids != [row["row_id"] for row in expected] or len(set(ids)) != len(ids):
                raise ValueError(f"Incorrect row IDs or row order in {name}")
            for row, source in zip(result, expected):
                if task == "a":
                    p = float(row["trip_prob"])
                    valid = 0 <= p <= 1 and row["trip_flag"] == str(int(p >= meta["threshold"]))
                elif task == "b":
                    mw = float(row["demand_mw"])
                    valid = np.isfinite(mw) and mw >= 0
                else:
                    valid = row["shed"] in ("0", "1") and (source["feeder_id"] not in protected or row["shed"] == "0")
                if not valid:
                    raise ValueError(f"Invalid prediction in {name} for {source['row_id']}")
            counts[task] = len(result)
    return counts


def benchmark(test, baseline, selected, out, reference_cli=None):
    cli = Path(__file__).resolve().parents[1] / "feeder24.py"
    reference_cli = reference_cli or cli
    scripts = {"baseline": (reference_cli, baseline), "selected": (cli, selected)}
    times = {key: [] for key in scripts}
    hashes, rows = {}, {}
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(dir=out) as folder:
        for run in range(5):
            for key in (list(scripts) if run % 2 == 0 else list(reversed(scripts))):
                script, model = scripts[key]
                dest = out / "submissions" if key == "selected" else Path(folder) / key
                start = perf_counter()
                subprocess.run([sys.executable, str(script), "predict", "--test", str(test),
                                "--out", str(dest), "--model", str(model)], env=env,
                               stdout=subprocess.DEVNULL, check=True)
                times[key].append(perf_counter() - start)
                digest = hashlib.sha256((dest / "predictions.zip").read_bytes()).hexdigest()
                if key in hashes and hashes[key] != digest:
                    raise ValueError(f"{key} output changed across CPU inference runs")
                hashes[key] = digest
                if run == 0:
                    rows[key] = check_outputs(test, model, dest)
            print(f"CPU inference pair {run + 1}/5 complete.", flush=True)
    report = {"python": platform.python_version(), "machine": platform.machine(), "numpy": np.__version__,
              "baseline_engine": "published" if reference_cli != cli else "current"}
    for key, (_, path) in scripts.items():
        report[key] = {"seconds": times[key], "median_seconds": median(times[key]), "model_bytes": path.stat().st_size,
                       "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "prediction_zip_sha256": hashes[key], "rows": rows[key]}
    return report


def result_card(hardware, frozen, confirmation, benchmark_result):
    base, new = confirmation["baseline"], confirmation["candidate"]
    recipe = frozen["recipe"]
    verdict = "Promoted the frozen candidate." if confirmation["promoted"] else "Retained the published baseline."
    folds = ", ".join(f"{m} {g:+.2%}" for m, g in zip(frozen["development_months"],
                                                       frozen["development_relative_gains"]))
    rows = [
        ("Trip ROC-AUC", base["trip"]["auc"], new["trip"]["auc"]),
        ("Trip F1", base["trip"]["f1"], new["trip"]["f1"]),
        ("Demand RMSE, MW", base["demand"]["rmse_mw"], new["demand"]["rmse_mw"]),
        ("Station RMSE, MW", base["demand"]["station_rmse_mw"], new["demand"]["station_rmse_mw"]),
        ("Evening station RMSE, MW", base["demand"]["station_evening_18_22_rmse_mw"],
         new["demand"]["station_evening_18_22_rmse_mw"]),
        ("Simulated plan cost", base["plan"]["plan_cost"], new["plan"]["plan_cost"]),
        ("Breaker hours", base["plan"]["plan_breaker_hours"], new["plan"]["plan_breaker_hours"]),
    ]
    def format_number(value):
        return "Unavailable" if value is None else f"{value:,.4f}"
    table = "\n".join(f"| {label} | {format_number(a)} | {format_number(b)} |" for label, a, b in rows)
    device = hardware.get("nvidia_smi", hardware["task_type"])
    margin = "station-calibrated" if recipe["margin"] is None else f"{recipe['margin']:.1%}"
    time_b, time_s = benchmark_result["baseline"], benchmark_result["selected"]
    return (f"# FEEDER-24 optimization results\n\n{verdict} CatBoost {hardware['catboost_version']} "
            f"trained challengers on {device}. Inference uses NumPy on CPU.\n\n"
            f"The frozen trip depth was {recipe['trip_depth']} and the demand depth was {recipe['demand_depth']}. "
            f"Depth zero selects the published model family. The demand blend used {recipe['blend']:.0%} CatBoost. "
            f"The planner retained {recipe['width']} schedules with a {margin} margin.\n\n"
            f"Development gains were {folds}. Mean relative gain was {frozen['mean_relative_gain']:+.2%}. "
            f"The frozen configuration scored {confirmation['relative_gains']['overall']:+.2%} in June. "
            "The combined score gives equal weight to trip discrimination and detection together, "
            "demand error, and simulated planning cost.\n\n"
            "| June 2026 | Published model family | Frozen candidate |\n| --- | ---: | ---: |\n" + table +
            f"\n\nThe replay scored {base['plan']['complete_station_hours']} of {base['plan']['total_station_hours']} "
            "station-hours with observations for every commissioned feeder. Both plans received the same synthetic "
            "supply budget, calculated from the baseline forecast. Training history contains observed weather. "
            "Production receives forecast weather. The June baseline aggregates were known before this experiment.\n\n"
            f"Median CPU inference across five full runs was {time_b['median_seconds']:.2f} s for the published "
            f"artifact and {time_s['median_seconds']:.2f} s for the selected artifact. Model sizes were "
            f"{time_b['model_bytes']:,} and {time_s['model_bytes']:,} bytes.\n")
