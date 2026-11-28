"""Compare chronological challengers, freeze a recipe, and confirm it once in June."""

import calendar
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import zlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .challengers import blend_demand, demand_features, trip_features
from .demand import base_forecast, corrected, fit_demand, recent_corrections
from .evaluation import evaluate_plan, forecast_scores, station_days, trip_scores
from .inputs import catalog_from, feeder_values, training_data
from .planner import calibrate_errors
from .portable import export_checked, raw_predict
from .risk import fit_risk, logistic, predict_risk, risk_features, voltage_curves
from .training import choose_cut, demand_scores, save_model


MONTHS = ("2025-08", "2025-10", "2026-03")
CONFIRMATION = "2026-06"
DEPTHS = (4, 6, 8)
BLENDS = (0.25, 0.5, 0.75, 1.0)
PLANNERS = tuple(product((36, 72), (None, 0.005, 0.01, 0.02)))
BASELINE = dict(trip_depth=0, demand_depth=0, blend=0.0, width=36, margin=None)


def write_report(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(value, f, indent=2, allow_nan=False, default=lambda v: v.item())
            f.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def month_split(days, month):
    first = date.fromisoformat(month + "-01")
    last = first.replace(day=calendar.monthrange(first.year, first.month)[1])
    start = first - timedelta(days=28) if month != CONFIRMATION else first.replace(month=5)
    fit_end, first_eval, last_eval = map(days.index, (start, first, last))
    if fit_end <= 7:
        raise ValueError(f"Insufficient fitting history before {month}")
    return fit_end, np.arange(fit_end, first_eval), np.arange(first_eval, last_eval + 1)


def hardware(device):
    try:
        import catboost
    except ImportError as error:
        raise ValueError("Optimization requires CatBoost in the training runtime") from error

    info = {"task_type": device, "catboost_version": catboost.__version__, "numpy_version": np.__version__}
    if device == "GPU":
        from catboost.utils import get_gpu_device_count
        if get_gpu_device_count() < 1:
            raise RuntimeError("CatBoost could not detect a CUDA GPU on this runtime")
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True).strip()
    return info


def pool_for(x, target, day_indices, capacity):
    from catboost import Pool

    rows = x[day_indices]
    y = target[day_indices]
    ok = np.isfinite(y)
    if capacity is None:
        return Pool(rows[ok], label=y[ok])
    weight = np.broadcast_to(capacity ** 2, y.shape)
    return Pool(rows[ok], label=(y / capacity)[ok], weight=weight[ok])


def fit_tree(task, depth, device, fit, calibration=None, iterations=650):
    from catboost import CatBoostClassifier, CatBoostRegressor

    cls = CatBoostClassifier if task == "trip" else CatBoostRegressor
    opts = dict(iterations=iterations, learning_rate=0.05, depth=depth, task_type=device,
                random_seed=8024, verbose=False, allow_writing_files=False, thread_count=2,
                loss_function="Logloss" if task == "trip" else "RMSE", boosting_type="Plain")
    model = cls(**opts)
    if calibration is None:
        model.fit(fit, verbose=False)
    else:
        model.fit(fit, eval_set=calibration, early_stopping_rounds=45, use_best_model=True, verbose=False)
    if model.get_all_params().get("task_type", model.get_param("task_type")).upper() != device:
        raise RuntimeError(f"Unexpected CatBoost training backend for {task}")
    return model


def measured_prediction(fn):
    start = perf_counter()
    result = fn()
    return result, perf_counter() - start


def forest_bytes(forest):
    stream = io.BytesIO()
    np.savez_compressed(stream, **forest)
    return stream.tell()


@dataclass
class Fold:
    month: str
    actual_cal: np.ndarray
    actual_eval: np.ndarray
    capacity: np.ndarray
    catalog: dict
    cases: list
    base: np.ndarray
    strength: float
    dates: dict
    ratios: dict = field(default_factory=dict)
    trip: dict = field(default_factory=dict)
    demand: dict = field(default_factory=dict)
    plans: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    rounds: dict = field(default_factory=lambda: {"trip": {}, "demand": {}})
    costs: dict = field(default_factory=dict)
    sizes: dict = field(default_factory=dict)

    def predictions(self, depth, blend):
        if not depth:
            return self.base
        return blend_demand(self.base, self.ratios[depth], self.capacity, blend)

    def evaluate_demand(self, depth, blend):
        key = (depth, blend)
        if key not in self.demand:
            forecast = self.predictions(depth, blend)[len(self.actual_cal):]
            self.demand[key] = forecast_scores(self.actual_eval, forecast, self.cases)
        return self.demand[key]

    def errors(self, depth, blend):
        cal = self.predictions(depth, blend)[:len(self.actual_cal)]
        return calibrate_errors(self.actual_cal, cal, self.catalog)

    def evaluate_plans(self, depth, blend, settings):
        forecast = self.predictions(depth, blend)
        errors = self.errors(depth, blend)
        for width, margin in settings:
            key = (depth, blend, width, margin)
            if key not in self.plans:
                metric, seconds = measured_prediction(lambda: evaluate_plan(
                    self.cases, forecast[len(self.actual_cal):], errors, width, margin))
                self.plans[key] = metric
                self.costs["plan", key] = seconds

    def metrics(self, recipe):
        a, b, mix, width, margin = unpack(recipe)
        return dict(trip=self.trip[a], demand=self.demand[b, mix], plan=self.plans[b, mix, width, margin])

    def as_report(self):
        return {"dates": self.dates, "history_strength": self.strength, "rounds": self.rounds,
                "trip": self.trip, "demand": [{"depth": k[0], "blend": k[1], **v} for k, v in self.demand.items()],
                "plan": [{"depth": k[0], "blend": k[1], "width": k[2], "margin": k[3], **v}
                         for k, v in self.plans.items()]}


def reference_fold(data, catalog, labels, month):
    fit_end, cal, test = month_split(data.days, month)
    selected, history = np.r_[cal, test], range(test[-1] + 1)
    fit_ix = np.arange(7, fit_end)
    clean = data.clean_load().reshape(len(data.days), 24, -1)
    capacity = feeder_values(catalog, "capacity_mw")
    dates = {"fit_end": data.days[fit_end - 1].isoformat(),
             "calibration": [data.days[i].isoformat() for i in (cal[0], cal[-1])],
             "evaluation": [data.days[i].isoformat() for i in (test[0], test[-1])]}
    print(f"{month} fitting through {dates['fit_end']}.", flush=True)
    coefficients = fit_demand(data, catalog, fit_end)
    curves = voltage_curves(data, catalog, fit_end)
    base = base_forecast(data, catalog, coefficients)
    shifts = recent_corrections(data, base, selected)
    strength = min((0.0, 0.4, 0.7, 1.0), key=lambda s: demand_scores(
        clean[cal], corrected(base[cal], shifts[:len(cal)], s))["rmse_mw"])
    forecast = corrected(base[selected], shifts, strength)
    cases = station_days(catalog, [data.days[i] for i in test], clean[test], forecast[len(cal):])
    fold = Fold(month, clean[cal], clean[test], capacity, catalog, cases, forecast, strength, dates)
    features = risk_features(data, catalog, base, curves, history)
    risk = fit_risk(features[fit_ix], labels[fit_ix])
    prob, seconds = measured_prediction(lambda: predict_risk(risk, features[selected]))
    fold.costs["trip", 0] = seconds
    fold.sizes["trip", 0] = len(zlib.compress(json.dumps(risk).encode()))
    fold.costs["demand", 0] = fold.sizes["demand", 0] = 0
    cut = choose_cut(prob[:len(cal)], labels[cal])
    fold.thresholds[0] = cut
    fold.trip[0] = trip_scores(prob[len(cal):], labels[test], cut)
    return fold, base, curves, features, prob


def build_fold(data, catalog, labels, demand_x, month, trip_depths, demand_depths, device):
    fold, base, curves, features, _ = reference_fold(data, catalog, labels, month)
    fit_end, cal, test = month_split(data.days, month)
    selected, history = np.r_[cal, test], range(test[-1] + 1)
    fit_ix = np.arange(7, fit_end)
    capacity = fold.capacity
    clean = data.clean_load().reshape(len(data.days), 24, -1)
    if trip_depths:
        trip_x = trip_features(data, catalog, curves, features, history)
    for task, depths in (("trip", trip_depths), ("demand", demand_depths)):
        if not depths:
            continue
        x, y, cap = (trip_x, labels, None) if task == "trip" else (demand_x, clean, capacity)
        fitting, tuning = pool_for(x, y, fit_ix, cap), pool_for(x, y, cal, cap)
        for depth in depths:
            model = fit_tree(task, depth, device, fitting, tuning)
            forest = export_checked(model, x[cal])
            predicted, seconds = measured_prediction(lambda: raw_predict(forest, x[selected]))
            fold.rounds[task][depth] = int(model.tree_count_)
            fold.costs[task, depth] = seconds
            fold.sizes[task, depth] = forest_bytes(forest)
            if task == "trip":
                p = logistic(predicted)
                cut = choose_cut(p[:len(cal)], labels[cal])
                fold.thresholds[depth] = cut
                fold.trip[depth] = trip_scores(p[len(cal):], labels[test], cut)
            else:
                fold.ratios[depth] = predicted
            print(f"{month} {task} depth {depth}, {model.tree_count_} trees on {device}.", flush=True)
    return fold


def unpack(recipe):
    return tuple(recipe[k] for k in ("trip_depth", "demand_depth", "blend", "width", "margin"))


def relative(ours, baseline):
    trip = (ours["trip"]["auc"] / baseline["trip"]["auc"] + ours["trip"]["f1"] / baseline["trip"]["f1"]) / 2 - 1
    demand = 1 - ours["demand"]["rmse_mw"] / baseline["demand"]["rmse_mw"]
    plan = 1 - ours["plan"]["plan_cost"] / baseline["plan"]["plan_cost"]
    return {"trip": trip, "demand": demand, "plan": plan, "overall": (trip + demand + plan) / 3}


def select_recipe(folds, finalists):
    best, best_rank, best_gains = BASELINE.copy(), (0.0, 0.0, 0), [0.0] * len(folds)
    references = [fold.metrics(BASELINE) for fold in folds]
    for a, (b, blend), (width, margin) in product([0, *DEPTHS], finalists, PLANNERS):
        recipe = dict(trip_depth=a, demand_depth=b, blend=blend, width=width, margin=margin)
        gains = [relative(f.metrics(recipe), ref)["overall"] for f, ref in zip(folds, references)]
        mean = float(np.mean(gains))
        if mean <= 0 or sum(g > 0 for g in gains) < 2:
            continue
        time = sum(f.costs["trip", a] + f.costs["demand", b] + f.costs["plan", (b, blend, width, margin)]
                   for f in folds)
        size = sum(f.sizes["trip", a] + f.sizes["demand", b] for f in folds)
        rank = (round(mean, 12), -time, -size)
        if rank > best_rank:
            best, best_rank, best_gains = recipe, rank, gains
    return best, best_gains


def refit(data, catalog, labels, demand_x, recipe, settings, device, path):
    n = len(data.days)
    ix = np.arange(7, n)
    a, b, _, _, _ = unpack(recipe)
    coeff, curves = fit_demand(data, catalog, n), voltage_curves(data, catalog, n)
    base = base_forecast(data, catalog, coeff)
    risk_x = risk_features(data, catalog, base, curves, range(n))
    legacy_risk = None if a else fit_risk(risk_x[ix], labels[ix])
    forests = {}
    for task, depth in (("trip", a), ("demand", b)):
        if not depth:
            continue
        if task == "trip":
            x = trip_features(data, catalog, curves, risk_x, range(n))
            pool = pool_for(x, labels, ix, None)
        else:
            x = demand_x
            clean = data.clean_load().reshape(n, 24, -1)
            pool = pool_for(x, clean, ix, feeder_values(catalog, "capacity_mw"))
        rounds = settings["rounds"][task]
        trained = fit_tree(task, depth, device, pool, iterations=rounds)
        forests[task] = export_checked(trained, x[-7:])
    save_model(path, catalog, legacy_risk, coeff, curves, settings["strength"], settings["cutoff"],
               settings["errors"], recipe, forests)


def develop(data, catalog, labels, device, out):
    past_end = month_split(data.days, MONTHS[-1])[2][-1] + 1
    x = demand_features(data, catalog, range(past_end))
    folds = [build_fold(data, catalog, labels, x, m, DEPTHS, DEPTHS, device) for m in MONTHS]
    candidates = [(0, 0.0), *product(DEPTHS, BLENDS)]
    for fold in folds:
        for depth, blend in candidates:
            fold.evaluate_demand(depth, blend)
    def demand_rank(k):
        return np.mean([f.demand[k]["rmse_mw"] / f.demand[0, 0.0]["rmse_mw"] for f in folds])
    finalists = [(0, 0.0), *sorted(candidates[1:], key=demand_rank)[:2]]
    for fold in folds:
        for depth, blend in finalists:
            print(f"{fold.month} replaying demand depth {depth}, weight {blend}.", flush=True)
            fold.evaluate_plans(depth, blend, PLANNERS)
    recipe, development_gains = select_recipe(folds, finalists)
    frozen = dict(recipe=recipe, development_months=MONTHS, demand_finalists=finalists,
                  development_relative_gains=development_gains,
                  mean_relative_gain=float(np.mean(development_gains)))
    write_report(out / "development.json", {f.month: f.as_report() for f in folds})
    return frozen


def confirm_recipe(data, catalog, labels, x, recipe, device, fingerprint):
    a, b, blend, width, margin = unpack(recipe)
    confirm = build_fold(data, catalog, labels, x, CONFIRMATION, [a] if a else [], [b] if b else [], device)
    for depth, mix, settings in ((0, 0.0, [(36, None)]), (b, blend, [(width, margin)])):
        confirm.evaluate_demand(depth, mix)
        confirm.evaluate_plans(depth, mix, settings)
    baseline, candidate = confirm.metrics(BASELINE), confirm.metrics(recipe)
    gains = relative(candidate, baseline)
    promoted = bool(recipe != BASELINE and gains["overall"] > 0)
    settings = dict(strength=confirm.strength, cutoff=confirm.thresholds[a], errors=confirm.errors(b, blend),
                    rounds={task: confirm.rounds[task].get(d) for task, d in (("trip", a), ("demand", b))})
    return dict(frozen_sha256=fingerprint, dates=confirm.dates, calibration=settings, baseline=baseline,
                candidate=candidate, relative_gains=gains, promoted=promoted,
                prior_baseline_june_aggregates_known=True)


def experiment_id(data_root, baseline_model, device):
    digest = hashlib.sha256(device.encode())
    paths = [baseline_model, data_root / "feeders.csv", data_root / "calendar.csv",
             *sorted((data_root / "train").glob("*.csv")),
             *sorted(p for p in (data_root / "test").glob("*.csv") if not p.name.startswith("sample_")),
             *sorted(Path(__file__).parent.glob("*.py"))]
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def optimize(data_root, out, baseline_model, device, reference_cli=None):
    from .verification import benchmark, result_card

    start = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    output_model = out / "feeder24.npz"
    if output_model.resolve() == baseline_model.resolve():
        raise ValueError("Use a separate output directory to preserve the published baseline")
    identity = experiment_id(data_root, baseline_model, device)
    with (out / ".experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"An experiment is already running in {out}") from error
        info = hardware(device)
        print(f"Training backend {info}", flush=True)
        catalog = catalog_from(data_root)
        data, labels = training_data(data_root, catalog)
        freeze_path = out / "frozen.json"
        if freeze_path.exists():
            frozen = json.loads(freeze_path.read_text())
            if frozen.get("experiment_id") != identity:
                raise ValueError("Frozen experiment uses different inputs or code. Use a separate output directory.")
        else:
            write_report(out / "hardware.json", info)
            frozen = develop(data, catalog, labels, device, out)
            frozen["experiment_id"] = identity
            write_report(freeze_path, frozen)
        fingerprint = hashlib.sha256(freeze_path.read_bytes()).hexdigest()
        recipe = frozen["recipe"]
        x = demand_features(data, catalog, range(len(data.days))) if recipe["demand_depth"] else None
        confirmation_path = out / "confirmation.json"
        if confirmation_path.exists():
            record = json.loads(confirmation_path.read_text())
            if record["frozen_sha256"] != fingerprint:
                raise ValueError("Confirmation does not match the frozen recipe")
        else:
            print(f"Frozen recipe {recipe}. Starting June confirmation.", flush=True)
            record = confirm_recipe(data, catalog, labels, x, recipe, device, fingerprint)
            write_report(confirmation_path, record)
        benchmark_path = out / "benchmark.json"
        if output_model.is_file() and benchmark_path.is_file():
            prior = json.loads(benchmark_path.read_text())
            if prior["selected"]["model_sha256"] == hashlib.sha256(output_model.read_bytes()).hexdigest():
                from .verification import check_outputs
                check_outputs(data_root / "test", output_model, out / "submissions")
                (out / "MODEL_CARD.md").write_text(result_card(info, frozen, record, prior), encoding="utf-8")
                print(f"Verified completed experiment in {out}.", flush=True)
                return
        if record["promoted"]:
            refit(data, catalog, labels, x, recipe, record["calibration"], device, output_model)
        else:
            tmp = out / ".baseline.npz.tmp"
            shutil.copyfile(baseline_model, tmp)
            os.replace(tmp, output_model)
        timing = benchmark(data_root / "test", baseline_model, output_model, out, reference_cli)
        timing["elapsed_this_invocation_seconds"] = perf_counter() - start
        write_report(benchmark_path, timing)
        (out / "MODEL_CARD.md").write_text(result_card(info, frozen, record, timing), encoding="utf-8")
        print(f"Experiment complete. Promoted {record['promoted']}. Results in {out}.", flush=True)
