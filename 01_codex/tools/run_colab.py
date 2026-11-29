"""Launch one isolated Colab CLI session and download its results."""

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from statistics import mean, median


def verify_components(frozen, confirm, timing):
    tasks = {"trip", "demand", "plan"}
    months = confirm["months"]
    if set(months) != set(frozen["confirmation_months"]) or set(frozen["choices"]) != tasks:
        raise ValueError("Incomplete frozen component comparison")
    for comparison in ("baseline", "selected"):
        samples = timing[comparison]["seconds"]
        if len(samples) != 5 or any(not math.isfinite(s) or s <= 0 for s in samples):
            raise ValueError("Expected five complete inference timings per implementation")
        if timing[comparison]["median_seconds"] != median(samples):
            raise ValueError("Reported inference median differs from its five timings")
    speed_passed = timing["selected"]["median_seconds"] <= timing["baseline"]["median_seconds"]
    if speed_passed != confirm["speed_passed"]:
        raise ValueError("Speed decision disagrees with the measured inference times")
    accuracy = {}
    for task, choice in frozen["choices"].items():
        scores = []
        for record in months.values():
            result = record[task]
            base, candidate = result["baseline"], result["candidate"]
            if task == "trip":
                auc, f1 = (candidate[k] / base[k] - 1 for k in ("auc", "f1"))
                primary, extra = (auc + f1) / 2, (auc, f1)
            elif task == "demand":
                primary = 1 - candidate["rmse_mw"] / base["rmse_mw"]
                extra = (primary,)
            else:
                primary = 1 - candidate["mean_cost"] / base["mean_cost"]
                extra = (1 - candidate["by_supply"]["1.0"]["plan_cost"] /
                         base["by_supply"]["1.0"]["plan_cost"],)
            if not math.isclose(primary, result["candidate_gain"], abs_tol=1e-12):
                raise ValueError(f"Reported {task} gain differs from the scores")
            scores.append((primary, extra))
        wins = all(g > 0 for g, _ in scores)
        secondary = zip(*(extra for _, extra in scores))
        accuracy[task] = choice if wins and all(mean(metric) >= 0 for metric in secondary) else "baseline"
    deployed = accuracy if speed_passed else dict.fromkeys(tasks, "baseline")
    if accuracy != confirm["accuracy_choices"] or deployed != confirm["deployed_choices"]:
        raise ValueError("Deployed components disagree with the recorded comparisons")
    if confirm["promoted"] != any(k != "baseline" for k in deployed.values()):
        raise ValueError("Component promotion disagrees with the deployed choices")
    return str(deployed)


def verify_result(archive, bundle):
    def read_json(name):
        return json.loads(archive.read(name))

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    if archive.testzip():
        raise ValueError("Damaged result download")
    status = read_json("completion.json")
    if status["status"] != "complete":
        return status
    if status["input_sha256"] != sha(bundle.read_bytes()):
        raise ValueError("Colab result belongs to a different input bundle")
    hardware = read_json("hardware.json")
    if hardware["task_type"] != "GPU" or not hardware.get("nvidia_smi"):
        raise ValueError("GPU result is missing its hardware record")
    frozen = read_json("frozen.json")
    confirm = read_json("confirmation.json")
    if sha(archive.read("frozen.json")) != confirm["frozen_sha256"]:
        raise ValueError("Confirmation does not match the frozen recipe")
    scores = read_json("benchmark.json")
    if frozen.get("experiment") == "components":
        timing = read_json("challenger-benchmark.json") if "challenger-benchmark.json" in archive.namelist() else scores
        decision = verify_components(frozen, confirm, timing)
    else:
        gains = frozen["development_relative_gains"]
        eligible = len(gains) == 3 and sum(gains) > 0 and sum(g > 0 for g in gains) >= 2
        if confirm["promoted"] != (eligible and confirm["relative_gains"]["overall"] > 0):
            raise ValueError("Promotion decision disagrees with the recorded scores")
        decision = f"June combined gain {confirm['relative_gains']['overall']:+.2%}"
    selected = scores["selected"]
    with zipfile.ZipFile(bundle) as source:
        baseline_sha = sha(source.read("artifacts/feeder24.npz"))
    if scores["baseline"]["model_sha256"] != baseline_sha:
        raise ValueError("Benchmark used a different baseline artifact")
    model_sha = sha(archive.read("feeder24.npz"))
    if model_sha != selected["model_sha256"] or (not confirm["promoted"] and model_sha != baseline_sha):
        raise ValueError("Selected model checksum failed")
    predictions = archive.read("submissions/predictions.zip")
    if sha(predictions) != selected["prediction_zip_sha256"]:
        raise ValueError("Selected predictions checksum failed")
    with zipfile.ZipFile(io.BytesIO(predictions)) as csvs:
        for task in "abc":
            name = f"submission_{task}.csv"
            if csvs.read(name) != archive.read("submissions/" + name):
                raise ValueError(f"Prediction archive differs from {name}")
    if any(len(scores[key]["seconds"]) != 5 for key in ("baseline", "selected")):
        raise ValueError("CPU benchmark is incomplete")
    for name in ("development.json", "MODEL_CARD.md", "submissions/station_report.txt"):
        archive.getinfo(name)
    print(f"Verified {hardware['nvidia_smi']}. {decision}. "
          f"Promoted {confirm['promoted']}.", flush=True)
    return status


def run(bundle, result, wait_minutes, gpu, high_mem=False):
    result.parent.mkdir(parents=True, exist_ok=True)
    with result.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A launcher is already writing {result}")
        if result.exists():
            raise SystemExit(f"Result already exists at {result}. Use a new --result for another run.")
        deadline = time.monotonic() + wait_minutes * 60
        if not bundle.is_file():
            print(f"Waiting for {bundle}. GPU allocation starts when the bundle is ready.", flush=True)
        while not bundle.is_file():
            if time.monotonic() >= deadline:
                raise SystemExit(f"Input bundle missing at {bundle}")
            time.sleep(2)
        with tempfile.TemporaryDirectory(prefix="feeder24-cli-") as tmp:
            folder = Path(tmp)
            snapshot = folder / "input.zip"
            shutil.copyfile(bundle, snapshot)
            script = folder / "colab_job.py"
            with zipfile.ZipFile(snapshot) as archive:
                required = {"feeder24.py", "src/optimization.py", "data/feeders.csv",
                            "artifacts/feeder24.npz", "tools/colab_job.py"}
                if required.difference(archive.namelist()) or archive.testzip():
                    raise SystemExit("Input bundle is incomplete or damaged.")
                script.write_bytes(archive.read("tools/colab_job.py"))
            cli = ["colab", "--config", str(folder / "sessions.json")]
            name = "codex-feeder24-" + uuid.uuid4().hex[:10]
            options = [gpu] if gpu else ["L4", "A100", "T4"]
            for accelerator in options:
                print(f"Requesting a Colab {accelerator} for {name}.", flush=True)
                request = [*cli, "new", "-s", name, "--gpu", accelerator]
                if high_mem:
                    request.append("--high-mem")
                attempt = subprocess.run(request,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                print(attempt.stdout, end="", flush=True)
                if attempt.returncode == 0:
                    break
                if not any(message in attempt.stdout.lower() for message in
                           ("allocation refused", "backend rejected accelerator", "not available",
                            "service unavailable", "bad gateway", "gateway timeout", "read timed out")):
                    raise SystemExit(attempt.returncode)
            else:
                raise SystemExit("Colab could not allocate any of the requested GPUs.")
            try:
                subprocess.run([*cli, "upload", "-s", name, str(snapshot), "content/feeder24-input.zip"], check=True)
                try:
                    subprocess.run([*cli, "exec", "-s", name, "--timeout", "0", "-f", str(script)], check=True)
                finally:
                    with tempfile.NamedTemporaryFile(dir=result.parent, suffix=".zip", delete=False) as f:
                        partial = Path(f.name)
                    try:
                        subprocess.run([*cli, "download", "-s", name, "content/feeder24-result.zip",
                                        str(partial)], check=True)
                        with zipfile.ZipFile(partial) as archive:
                            status = verify_result(archive, snapshot)
                        os.replace(partial, result)
                    finally:
                        partial.unlink(missing_ok=True)
                    print(f"Downloaded {result}", flush=True)
                    if status["status"] != "complete":
                        raise SystemExit(f"Remote job failed. See run.log in {result}.")
            finally:
                subprocess.run([*cli, "stop", "-s", name], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(__file__).resolve().parents[2]
    parser.add_argument("--bundle", type=Path, default=default_dir / "codex-feeder24-gpu-input.zip")
    parser.add_argument("--result", type=Path, default=default_dir / "codex-feeder24-gpu-result.zip")
    parser.add_argument("--wait-minutes", type=float, default=60)
    parser.add_argument("--gpu", choices=("L4", "A100", "T4", "G4", "H100"))
    parser.add_argument("--high-mem", action="store_true", help="Request a Colab high-RAM runtime.")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing download locally.")
    args = parser.parse_args()
    if args.verify_only:
        with zipfile.ZipFile(args.result) as download:
            if verify_result(download, args.bundle)["status"] != "complete":
                raise SystemExit("Colab recorded an unsuccessful run. See run.log in the result ZIP.")
    else:
        run(args.bundle, args.result, args.wait_minutes, args.gpu, args.high_mem)
