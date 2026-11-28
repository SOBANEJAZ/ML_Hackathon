"""Run each fitted feeder model in an isolated Python process, then write the hybrid forecasts."""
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


def interpreter(model, override=None):
    selected = override or os.environ.get(f"FEEDER24_{model.upper()}_PYTHON")
    if selected:
        found = shutil.which(selected)
        if found is None:
            raise FileNotFoundError(f"Cannot execute {model} Python interpreter {selected!r}")
        # Keep the venv executable path: resolving its symlink would lose the venv.
        return os.path.abspath(found)
    for relative in ("bin/python", "Scripts/python.exe"):
        path = HERE / ".venvs" / model / relative
        if path.is_file():
            return str(path)
    return sys.executable


def run_components(test, static, destination, pythons):
    """Run all three native inference entry points and retain their logs."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    timings = {}
    with input_layout(test, static) as selected, native_identifiers(selected) as (query, inverse), \
            TemporaryDirectory(prefix="feeder24-native-", dir=destination.parent) as tmp:
        for model in MODELS:
            component = HERE / "components" / model
            output = Path(tmp) / model
            saved = destination / model
            saved.mkdir(exist_ok=True)
            output.mkdir(parents=True, exist_ok=True)
            commands = {
                "agy": ["-m", "src.predict", "--input-dir", query, "--static-dir", query.parent,
                        "--model-dir", component / "models", "--output-dir", output],
                "codex": ["feeder24.py", "predict", "--test", query, "--out", output],
                "retro": ["src/predict_folder.py", "--input_dir", query, "--root_data_dir", query.parent,
                          "--output_dir", output],
            }
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            overlay = env.get(f"FEEDER24_{model.upper()}_PYTHONPATH")
            if overlay:
                env["PYTHONPATH"] = overlay
            env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1")
            log = saved / "run.log"
            start = time.perf_counter()
            print(f"Running {model}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                process = subprocess.run([pythons[model], *map(str, commands[model])], cwd=component,
                                         env=env, stdout=stream, stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError(f"{model} failed with exit {process.returncode}:\n{log.read_text()[-3200:]}")
            restore_predictions(output, saved, inverse)
            timings[model] = round(time.perf_counter() - start, 3)
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", required=True, type=Path, help="Folder with target queries, supply and histories.")
    parser.add_argument("--static", required=True, type=Path, help="Directory containing feeders.csv and calendar.csv.")
    parser.add_argument("--out", required=True, type=Path, help="Directory for hybrid predictions and station dashboard.")
    for model in MODELS:
        parser.add_argument(f"--python-{model}", help=f"Python executable for {model}.")
    parser.add_argument("--keep-components", type=Path, help="Keep native output folders and their logs here.")
    parser.add_argument("--source-label", help="Dataset label shown in the station dashboard.")
    args = parser.parse_args()
    pythons = {model: interpreter(model, getattr(args, f"python_{model}")) for model in MODELS}
    start = time.perf_counter()
    with TemporaryDirectory(prefix="feeder24-models-") as tmp:
        native = (args.keep_components or Path(tmp)).resolve()
        if args.out.resolve() == native or args.out.resolve() in [native / model for model in MODELS]:
            parser.error("Separate the hybrid output directory from the native component directories")
        timings = run_components(args.test, args.static, native, pythons)
        folders = {model: native / model for model in MODELS}
        combine_from_folders(args.test, args.static, folders, args.out, dashboard=True,
                             source_label=args.source_label)
    elapsed = round(time.perf_counter() - start, 3)
    (args.out / "run.json").write_text(json.dumps({"component_seconds": timings, "elapsed_seconds": elapsed},
                                                  indent=2) + "\n", encoding="utf-8")
    print(f"Finished in {elapsed:.2f} seconds. Open {args.out.resolve() / 'dashboard.html'}")


if __name__ == "__main__":
    main()
