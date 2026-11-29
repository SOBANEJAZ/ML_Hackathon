from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path


def log_experiment(
    run_name: str,
    model_dir: str | Path,
    log_path: str | Path = "logs/experiments.csv",
    notes: str = "",
) -> None:
    mdir = Path(model_dir)
    lpath = Path(log_path)
    lpath.parent.mkdir(parents=True, exist_ok=True)

    mb = json.loads((mdir / "task_b_metrics.json").read_text()) if (mdir / "task_b_metrics.json").exists() else {}
    ma = json.loads((mdir / "task_a_metrics.json").read_text()) if (mdir / "task_a_metrics.json").exists() else {}
    mc = json.loads((mdir / "task_c_config.json").read_text()) if (mdir / "task_c_config.json").exists() else {}

    b_ens = mb.get("super_ensemble") or mb.get("ensemble") or {}
    a_ens = ma.get("super_ensemble") or ma.get("ensemble") or {}
    demand_blend = mdir / "demand_blend.json"
    if demand_blend.is_file():
        b_ens = json.loads(demand_blend.read_text())["validation"]["by_category_and_day"]

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": run_name,
        "b_all_rmse": round(b_ens.get("all", {}).get("rmse", 0.0), 5),
        "b_all_r2": round(b_ens.get("all", {}).get("r2", 0.0), 5),
        "b_juloct_rmse": round(b_ens.get("jul_oct_2025", {}).get("rmse", 0.0), 5),
        "b_post26_rmse": round(b_ens.get("post_split_2026", {}).get("rmse", 0.0), 5),
        "a_all_auc": round(a_ens.get("all", {}).get("auc", 0.0), 5),
        "a_nested_f1": round(ma.get("threshold", {}).get("nested_oof_f1", 0.0), 5),
        "a_thr": round(ma.get("threshold", {}).get("median_threshold", 0.0), 4),
        "a_juloct_auc": round(a_ens.get("jul_oct_2025", {}).get("auc", 0.0), 5),
        "c_best_cost": round(mc.get("best_val_cost", 0.0), 1),
        "c_oracle_cost": round(mc["oracle_val_cost"], 1) if "oracle_val_cost" in mc else "",
        "c_noshed_cost": round(mc.get("noshed_val_cost", 0.0), 1),
        "notes": notes,
    }

    write_header = not lpath.exists()
    with open(lpath, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"[ExpLog] Recorded {run_name} -> {lpath}")
