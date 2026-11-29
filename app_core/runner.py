"""Isolated inference runner executing any single FEEDER-24 model or all four models together."""
from __future__ import annotations

import csv
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

from app_core.inputs import PreparedInput, read_scoring_inputs
from app_core.registry import MODEL_BY_KEY, REPO_ROOT
from app_core.station_view import build_station_views, summarize_submission_files

OUTPUT_FILES = ("submission_a.csv", "submission_b.csv", "submission_c.csv")


def _load_hybrid_identifiers():
    spec = importlib.util.spec_from_file_location(
        "hybrid_identifiers", REPO_ROOT / "04_hybrid" / "identifiers.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO_ROOT / "04_hybrid"))
    try:
        spec.loader.exec_module(module)
    finally:
        if str(REPO_ROOT / "04_hybrid") in sys.path:
            sys.path.remove(str(REPO_ROOT / "04_hybrid"))
    return module


def resolve_python(model_key: str) -> str:
    override = os.environ.get(f"FEEDER24_{model_key.upper()}_PYTHON")
    if override:
        found = shutil.which(override) or (override if Path(override).is_file() else None)
        if found:
            return os.path.abspath(found)
    return sys.executable


def _build_env(model_key: str) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    overlay = env.get(f"FEEDER24_{model_key.upper()}_PYTHONPATH")
    if overlay:
        env["PYTHONPATH"] = overlay
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def _count_critical_violations(task_b_rows: list[dict], feeders: list[dict], sub_c_bytes: bytes) -> int:
    crit_set = {str(r["feeder_id"]) for r in feeders if int(float(r["critical"])) == 1}
    row_feeder = {str(r["row_id"]): str(r["feeder_id"]) for r in task_b_rows}
    import io

    reader = csv.DictReader(io.TextIOWrapper(io.BytesIO(sub_c_bytes), encoding="utf-8-sig", newline=""))
    return sum(1 for r in reader if int(float(r["shed"])) == 1 and row_feeder.get(str(r["row_id"])) in crit_set)


def run_single_model(
    model_key: str,
    prepared: PreparedInput,
    out_dir: Path,
    *,
    precomputed: dict[str, Path] | None = None,
) -> dict:
    """Run one numbered model in an isolated subprocess and return CSV bytes, views, and timing."""
    spec = MODEL_BY_KEY[model_key]
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    py = resolve_python(model_key)
    env = _build_env(model_key)
    start = time.perf_counter()

    if model_key == "hybrid":
        cmd = [
            py,
            str(spec.folder / "predict.py"),
            "--test", str(prepared.test),
            "--static", str(prepared.static),
            "--out", str(out_dir),
            "--no-dashboard",
            "--python-codex", resolve_python("codex"),
            "--python-agy", resolve_python("agy"),
            "--python-retro", resolve_python("retro"),
        ]
        for dep in ("codex", "agy", "retro"):
            if precomputed and dep in precomputed:
                cmd.extend([f"--from-{dep}", str(precomputed[dep])])
        proc = subprocess.run(cmd, cwd=spec.folder, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{spec.label} failed (exit {proc.returncode}):\n{(proc.stderr or proc.stdout)[-2500:]}")
    else:
        identifiers = _load_hybrid_identifiers()
        with identifiers.native_identifiers(prepared.test) as (query_dir, inverse), \
                tempfile.TemporaryDirectory(prefix=f"feeder24-{model_key}-") as raw_tmp:
            raw_out = Path(raw_tmp)
            if model_key == "codex":
                cmd = [py, "feeder24.py", "predict", "--test", str(query_dir), "--out", str(raw_out)]
            elif model_key == "agy":
                cmd = [
                    py, "-m", "src.predict",
                    "--input-dir", str(query_dir),
                    "--static-dir", str(query_dir.parent),
                    "--model-dir", str(spec.folder / "models"),
                    "--output-dir", str(raw_out),
                ]
            elif model_key == "retro":
                cmd = [
                    py, "src/predict_folder.py",
                    "--input_dir", str(query_dir),
                    "--root_data_dir", str(query_dir.parent),
                    "--output_dir", str(raw_out),
                ]
            else:
                raise ValueError(f"Unsupported model key: {model_key}")
            proc = subprocess.run(cmd, cwd=spec.folder, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"{spec.label} failed (exit {proc.returncode}):\n{(proc.stderr or proc.stdout)[-2500:]}"
                )
            identifiers.restore_predictions(raw_out, out_dir, inverse)

    elapsed = round(time.perf_counter() - start, 2)
    files = {name: (out_dir / name).read_bytes() for name in OUTPUT_FILES}
    scoring_data = read_scoring_inputs(prepared.test, prepared.static)
    summary = summarize_submission_files(files)
    summary["elapsed_sec"] = elapsed
    summary["n_windows"] = len({str(r["window_id"]) for r in scoring_data["task_b_rows"]})
    summary["task_c"]["critical_shed_violations"] = _count_critical_violations(
        scoring_data["task_b_rows"], scoring_data["feeders"], files["submission_c.csv"]
    )
    views = build_station_views(
        task_a_rows=scoring_data["task_a_rows"],
        task_b_rows=scoring_data["task_b_rows"],
        station_supply=scoring_data["station_supply"],
        feeders=scoring_data["feeders"],
        files=files,
    )
    return {
        "model_key": model_key,
        "label": spec.label,
        "elapsed_sec": elapsed,
        "files": files,
        "summary": summary,
        "windows": views["windows"],
        "stations": views["stations"],
        "station_views": views["station_views"],
    }


def run_models(
    selected_keys: list[str],
    prepared: PreparedInput,
    *,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Execute one or more models in order, reusing component outputs when Hybrid is also requested."""
    ordered = [k for k in ("codex", "agy", "retro", "hybrid") if k in selected_keys]
    if not ordered:
        raise ValueError("Select at least one model to run.")

    results: dict[str, dict] = {}
    precomputed_dirs: dict[str, Path] = {}
    scoring_data = read_scoring_inputs(prepared.test, prepared.static)

    with tempfile.TemporaryDirectory(prefix="feeder24-run-") as workspace:
        ws = Path(workspace)
        total = len(ordered)
        for idx, key in enumerate(ordered, start=1):
            spec = MODEL_BY_KEY[key]
            if progress_callback:
                progress_callback(idx, total, f"Running {spec.label}...")
            out_dir = ws / key
            res = run_single_model(key, prepared, out_dir, precomputed=precomputed_dirs)
            results[key] = res
            if key in {"codex", "agy", "retro"}:
                precomputed_dirs[key] = out_dir

    return {
        "models": ordered,
        "results": results,
        "scoring_inputs": scoring_data,
        "windows": results[ordered[0]]["windows"],
        "stations": results[ordered[0]]["stations"],
    }


def load_official_submissions() -> dict[str, dict]:
    """Load archived official submission CSV bytes and summary stats for all four models."""
    loaded = {}
    for key in ("codex", "agy", "retro", "hybrid"):
        spec = MODEL_BY_KEY[key]
        sub_dir = spec.submission_dir
        if not all((sub_dir / f).is_file() for f in OUTPUT_FILES):
            continue
        files = {f: (sub_dir / f).read_bytes() for f in OUTPUT_FILES}
        summary = summarize_submission_files(files)
        loaded[key] = {
            "spec": spec,
            "dir": sub_dir,
            "files": files,
            "summary": summary,
        }
    return loaded
