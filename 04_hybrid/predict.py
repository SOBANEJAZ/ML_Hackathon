"""Run sibling Codex, AGY, and Retro models in isolated processes and combine into Hybrid forecasts."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .combine import MODELS, combine_from_folders, input_layout
    from .identifiers import native_identifiers, restore_predictions
else:
    from combine import MODELS, combine_from_folders, input_layout
    from identifiers import native_identifiers, restore_predictions

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
COMPONENT_DIRS = {
    "codex": REPO_ROOT / "01_codex",
    "agy": REPO_ROOT / "02_agy",
    "retro": REPO_ROOT / "03_retro",
}


def interpreter(model, override=None):
    selected = override or os.environ.get(f"FEEDER24_{model.upper()}_PYTHON")
    if selected:
        found = shutil.which(selected) or (selected if Path(selected).is_file() else None)
        if found is None:
            raise FileNotFoundError(f"Cannot execute {model} Python interpreter {selected!r}")
        return os.path.abspath(found)
    for base in (HERE / ".venvs" / model, COMPONENT_DIRS[model] / ".venv", REPO_ROOT / ".venv"):
        for relative in ("bin/python", "Scripts/python.exe"):
            path = base / relative
            if path.is_file():
                return str(path)
    return sys.executable


def _component_command(model, component_dir, query, output):
    if model == "codex":
        return ["feeder24.py", "predict", "--test", query, "--out", output]
    if model == "agy":
        return [
            "-m", "src.predict",
            "--input-dir", query,
            "--static-dir", query.parent,
            "--model-dir", component_dir / "models",
            "--output-dir", output,
        ]
    if model == "retro":
        return [
            "src/predict_folder.py",
            "--input_dir", query,
            "--root_data_dir", query.parent,
            "--output_dir", output,
        ]
    raise ValueError(f"Unknown component model: {model}")


def run_components(test, static, destination, pythons, existing=None):
    """Run any missing component inference CLIs and return their output folders and timings."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    existing = existing or {}
    folders = {}
    timings = {}

    missing = [m for m in MODELS if not existing.get(m)]
    for model in MODELS:
        if existing.get(model):
            folders[model] = Path(existing[model]).resolve()
            timings[model] = 0.0

    if not missing:
        return folders, timings

    with input_layout(test, static) as selected, native_identifiers(selected) as (query, inverse), \
            TemporaryDirectory(prefix="feeder24-native-", dir=destination.parent) as tmp:
        for model in missing:
            component = COMPONENT_DIRS[model]
            if not component.is_dir():
                raise FileNotFoundError(f"Missing sibling component directory: {component}")
            output = Path(tmp) / model
            saved = destination / model
            saved.mkdir(exist_ok=True)
            output.mkdir(parents=True, exist_ok=True)
            cmd = _component_command(model, component, query, output)
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            overlay = env.get(f"FEEDER24_{model.upper()}_PYTHONPATH")
            if overlay:
                env["PYTHONPATH"] = overlay
            env.update(
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            log = saved / "run.log"
            start = time.perf_counter()
            print(f"Running {model} ({component.name})...", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                process = subprocess.run(
                    [pythons[model], *map(str, cmd)],
                    cwd=component,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            if process.returncode:
                raise RuntimeError(f"{model} failed with exit {process.returncode}:\n{log.read_text()[-3200:]}")
            restore_predictions(output, saved, inverse)
            folders[model] = saved
            timings[model] = round(time.perf_counter() - start, 3)
    return folders, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", required=True, type=Path, help="Folder with target queries, supply, and histories.")
    parser.add_argument("--static", type=Path, default=None, help="Directory with feeders.csv and calendar.csv.")
    parser.add_argument("--out", required=True, type=Path, help="Directory for Hybrid predictions and dashboard.")
    for model in MODELS:
        parser.add_argument(f"--python-{model}", help=f"Python executable for {model}.")
        parser.add_argument(f"--from-{model}", type=Path, help=f"Reuse precomputed {model} output folder.")
    parser.add_argument("--keep-components", type=Path, help="Keep native component outputs and logs here.")
    parser.add_argument("--no-upgrades", action="store_true", help="Skip per-component risk/demand calibration.")
    parser.add_argument("--no-dashboard", action="store_true", help="Skip generating standalone dashboard.html.")
    parser.add_argument("--source-label", help="Dataset label shown in dashboard.html.")
    args = parser.parse_args()

    static = args.static
    if static is None:
        if (args.test.parent / "feeders.csv").is_file():
            static = args.test.parent
        elif (args.test / "feeders.csv").is_file():
            static = args.test
        else:
            static = REPO_ROOT / "02_agy" / "models"

    pythons = {model: interpreter(model, getattr(args, f"python_{model}")) for model in MODELS}
    existing = {model: getattr(args, f"from_{model}") for model in MODELS if getattr(args, f"from_{model}")}
    start = time.perf_counter()
    with TemporaryDirectory(prefix="feeder24-models-") as tmp:
        native = (args.keep_components or Path(tmp)).resolve()
        folders, timings = run_components(args.test, static, native, pythons, existing=existing)
        combine_start = time.perf_counter()
        out = combine_from_folders(
            args.test,
            static,
            folders,
            args.out,
            dashboard=not args.no_dashboard,
            source_label=args.source_label,
            apply_upgrades=not args.no_upgrades,
        )
        combine_sec = round(time.perf_counter() - combine_start, 3)

    summary = {
        "elapsed_sec": round(time.perf_counter() - start, 3),
        "combine_sec": combine_sec,
        "component_sec": timings,
        "reused_components": sorted(existing),
        "upgrades_applied": not args.no_upgrades,
        "outputs": [f"submission_{t}.csv" for t in "abc"],
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Hybrid complete in {summary['elapsed_sec']:.2f}s -> {out}")


if __name__ == "__main__":
    main()
