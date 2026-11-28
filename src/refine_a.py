"""Evaluate a trip-history classifier against the saved Task A ensemble."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.metrics import f1_score, log_loss, roc_auc_score

from src.features import add_trip_intensity, get_task_a_feature_cols
from src.train_a import _add_te_features, _find_best_f1_threshold, _optimize_logit_blend, load_training_rows
from src.validation import FOLD_BOUNDS, get_purged_fold_masks, get_slice_masks


def stable_cutoff(y, probability):
    """Average F1 across a band of two percentage points before selecting the cutoff."""
    grid = np.linspace(0.05, 0.60, 221)
    order = np.argsort(probability)
    idx = np.searchsorted(probability[order], grid)
    positives = np.r_[np.cumsum(y[order][::-1])[::-1], 0]
    f1 = 2 * positives[idx] / np.maximum(y.sum() + len(y) - idx, 1)
    band = np.convolve(f1, np.ones(9) / 9, mode="valid")
    return float(grid[4 + np.argmax(band)])


def evaluate(data_dir: str, model_dir: Path, output_dir: Path) -> None:
    bundle = joblib.load(model_dir / "task_a_bundle.joblib")
    frame, _, trips = load_training_rows(data_dir, model_dir)
    frame = add_trip_intensity(frame, trips)
    oof = pd.read_pickle(model_dir / "task_a_oof.pkl")
    row_keys = ["window_id", "feeder_id", "date", "block", "fold", "trip"]
    if not frame[row_keys].equals(oof[row_keys]):
        raise ValueError("Task A training rows differ from the saved validation rows")

    y = frame["trip"].to_numpy()
    fold = frame["fold"].to_numpy()
    masks = [get_purged_fold_masks(frame["date"], fold, i) for i in range(len(FOLD_BOUNDS))]
    rate_cols = ["te_feeder_trip", "te_feeder_blk_trip"]
    keys = frame[["feeder_id", "block"]]
    features = get_task_a_feature_cols(frame) + rate_cols
    X = frame.reindex(columns=features).to_numpy(dtype=np.float32)
    pred = np.zeros(len(frame))
    parent_models = bundle["models"]["lgb_a_d4"]

    def rates(fit, held):
        _, encoded, _ = _add_te_features(keys.loc[fit], keys.loc[held], y[fit])
        return encoded[rate_cols].to_numpy(dtype=np.float32)

    for i, (train, valid) in enumerate(masks):
        for inner_train, inner_valid in masks:
            held = train & inner_valid
            if held.any():
                X[held, -2:] = rates(train & inner_train, held)
        X[valid, -2:] = rates(train, valid)
        rounds = int(np.median([m.best_iteration_ for j, m in enumerate(parent_models) if j != i]))
        model = clone(parent_models[i]).set_params(n_estimators=rounds, n_jobs=3)
        model.fit(X[train], y[train])
        pred[valid] = model.predict_proba(X[valid])[:, 1]
        print(f"Trip-risk fold {i + 1}: AUC {roc_auc_score(y[valid], pred[valid]):.5f}", flush=True)

    names = list(bundle["super_weights"])
    with np.load(model_dir / "gpu" / "gpu_task_a_oof.npz") as gpu:
        base = {name: gpu[name].astype(float) if name in gpu else oof[f"oof_{name}"].to_numpy() for name in names}
    logits = np.column_stack([logit(np.clip(base[k], 1e-6, 1 - 1e-6)) for k in names])
    new_logits = logit(np.clip(pred, 1e-6, 1 - 1e-6))
    results = {}
    base_scores = []
    for _, valid in masks:
        weights = _optimize_logit_blend({k: base[k][~valid] for k in names}, y[~valid])
        base_scores.append(logits @ np.array([weights[k] for k in names]))
    cutoffs = []
    for label in ("baseline", "candidate_raw_cutoff", "candidate"):
        probs = np.zeros(len(y))
        flags = np.zeros(len(y), dtype=bool)
        thresholds = []
        for (_, valid), score in zip(masks, base_scores):
            if label != "baseline":
                score = 0.5 * (score + new_logits)
            p = expit(score)
            if label == "candidate":
                threshold = stable_cutoff(y[~valid], p[~valid])
            else:
                threshold, _ = _find_best_f1_threshold(y[~valid], p[~valid])
            thresholds.append(threshold)
            probs[valid] = p[valid]
            flags[valid] = p[valid] >= threshold
        results[label] = {
            name: {"auc": float(roc_auc_score(y[m], probs[m])), "f1": float(f1_score(y[m], flags[m])),
                   "logloss": float(log_loss(y[m], probs[m]))}
            for name, m in get_slice_masks(frame["date"]).items()
        }
        if label == "candidate":
            cutoffs = thresholds

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"scores": results, "fold_thresholds": cutoffs, "blend_weight": 0.5}
    before, after = (results[name]["all"] for name in ("baseline", "candidate"))
    improved = after["auc"] > before["auc"] and after["f1"] > before["f1"]
    report["selected"] = improved
    (output_dir / "trip_refinement.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.data_dir, args.model_dir, args.output_dir)
