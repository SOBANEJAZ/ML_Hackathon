"""Fit demand blend weights by feeder category and workday status."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import r2_score, root_mean_squared_error

from src.clean import load_static_tables
from src.features import CATEGORY_MAP
from src.validation import FOLD_BOUNDS, get_purged_fold_masks, get_slice_masks


def fit_weights(error_moment):
    """Minimize the mean squared ensemble error over nonnegative weights summing to one."""
    n = len(error_moment)
    result = minimize(
        lambda w: w @ error_moment @ w, np.full(n, 1 / n), jac=lambda w: 2 * error_moment @ w,
        method="SLSQP", bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.maximum(0, result.x)
    return weights / weights.sum()


def train(model_dir: Path, data_dir: Path, output_dir: Path):
    rows = pd.read_pickle(model_dir / "task_b_oof.pkl")
    metrics = json.loads((model_dir / "task_b_metrics.json").read_text())
    names = [name for name, weight in metrics["weights"].items() if weight > 0]
    with np.load(model_dir / "gpu" / "gpu_task_b_oof.npz") as gpu:
        predictions = np.column_stack([gpu[k] if k in gpu else rows[f"oof_{k}"] for k in names])
    feeders, calendar = load_static_tables(data_dir)
    category = rows["feeder_id"].map(feeders.set_index("feeder_id")["category"]).map(CATEGORY_MAP)
    holiday = rows["date"].map(calendar.set_index("date")["is_holiday"]).fillna(0)
    offday = rows["date"].dt.day_of_week.eq(6) | holiday.eq(1)
    group = (2 * category + offday).to_numpy()

    y = rows["load_mw"].to_numpy()
    fold = rows["fold"].to_numpy()
    supported = np.isfinite(predictions).all(axis=1) & (fold >= 0)
    clean = supported & np.isfinite(y) & rows["is_pure_clean"].eq(1).to_numpy()
    error = predictions - y[:, None]

    def fit(mask):
        global_moment = error[mask].T @ error[mask] / mask.sum()
        by_group = {}
        for key in np.unique(group[mask]):
            local = error[mask & (group == key)]
            # Give the overall error distribution the weight of 5,000 rows in each group.
            moment = (local.T @ local + 5000 * global_moment) / (len(local) + 5000)
            by_group[str(int(key))] = fit_weights(moment).tolist()
        return fit_weights(global_moment), by_group

    baseline = rows["pred_demand_mw"].to_numpy(copy=True)
    candidate = baseline.copy()
    for i in range(len(FOLD_BOUNDS)):
        outer_train, valid = get_purged_fold_masks(rows["date"], fold, i)
        global_weights, weights = fit(outer_train & clean)
        keep = valid & supported
        baseline[keep] = predictions[keep] @ global_weights
        candidate[keep] = baseline[keep]
        for key, w in weights.items():
            idx = keep & (group == int(key))
            candidate[idx] = predictions[idx] @ w

    slices = get_slice_masks(rows["date"])
    report = {}
    for name, values in (("global", baseline), ("by_category_and_day", candidate)):
        report[name] = {}
        for label, subset in slices.items():
            idx = clean & subset
            report[name][label] = {"rmse": float(root_mean_squared_error(y[idx], values[idx])),
                                   "r2": float(r2_score(y[idx], values[idx])), "n": int(idx.sum())}
    _, full_weights = fit(clean)
    config = {"components": names, "weights": full_weights, "validation": report}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "demand_blend.json").write_text(json.dumps(config, indent=2) + "\n")
    rows["dispatch_demand_mw"] = candidate
    rows.to_pickle(output_dir / "task_b_oof.pkl")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    train(args.model_dir, args.data_dir, args.output_dir)
