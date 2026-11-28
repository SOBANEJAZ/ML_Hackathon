"""Launch one isolated Colab CLI session and download its results."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path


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
    if frozen.get("experiment") == "components":
        if set(confirm["months"]) != set(frozen["confirmation_months"]):
            raise ValueError("Missing a frozen confirmation month")
        for task, key in confirm["deployed_choices"].items():
            if key == "baseline":
                continue
            gains = [m[task]["candidate_gain"] for m in confirm["months"].values()]
            if key != frozen["choices"][task] or not confirm["speed_passed"] or min(gains) <= 0:
                raise ValueError(f"{task} deployment disagrees with the recorded comparisons")
        if confirm["promoted"] != any(k != "baseline" for k in confirm["deployed_choices"].values()):
            raise ValueError("Component promotion decision disagrees with the deployed choices")
        decision = str(confirm["deployed_choices"])
    else:
        gains = frozen["development_relative_gains"]
        eligible = len(gains) == 3 and sum(gains) > 0 and sum(g > 0 for g in gains) >= 2
        if confirm["promoted"] != (eligible and confirm["relative_gains"]["overall"] > 0):
            raise ValueError("Promotion decision disagrees with the recorded scores")
        decision = f"June combined gain {confirm['relative_gains']['overall']:+.2%}"
    scores = read_json("benchmark.json")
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


def run(bundle, result, wait_minutes, gpu):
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
                attempt = subprocess.run([*cli, "new", "-s", name, "--gpu", accelerator],
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                print(attempt.stdout, end="", flush=True)
                if attempt.returncode == 0:
                    break
                if not any(message in attempt.stdout.lower() for message in
                           ("allocation refused", "backend rejected accelerator", "not available")):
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
    parser.add_argument("--gpu", choices=("L4", "A100", "T4"))
    args = parser.parse_args()
    run(args.bundle, args.result, args.wait_minutes, args.gpu)
