"""Execute the uploaded FEEDER-24 experiment inside a fresh Colab GPU runtime."""

import json
import os
import hashlib
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path


def run_job():
    content = Path("/content")
    root = content / "codex-feeder24"
    root.mkdir()
    out = root / "result"
    out.mkdir()
    status = {"status": "failed"}
    with (out / "run.log").open("w", buffering=1) as log:
        def execute(*args):
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            with subprocess.Popen(args, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1, env=env) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                if child.wait():
                    raise RuntimeError(f"{args[0]} exited with status {child.returncode}")

        try:
            with zipfile.ZipFile(content / "feeder24-input.zip") as archive:
                archive.extractall(root)
            manifest = json.loads((root / "input-manifest.json").read_text())
            for name, digest in manifest["sha256"].items():
                if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Input checksum mismatch for {name}")
            status["input_sha256"] = hashlib.sha256((content / "feeder24-input.zip").read_bytes()).hexdigest()
            execute("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv")
            execute(sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "catboost>=1.2.8,<2")
            execute(sys.executable, "-m", "unittest", "discover", "-s", "tests")
            command = {"joint": "optimize", "components": "refine"}[manifest.get("experiment", "joint")]
            execute(sys.executable, "-u", "feeder24.py", command, "--data", "data",
                    "--out", "result", "--device", "GPU")
            status["status"] = "complete"
        except Exception:
            log.write(traceback.format_exc())
            traceback.print_exc()
        finally:
            (out / "completion.json").write_text(json.dumps(status) + "\n")
            with zipfile.ZipFile(content / "feeder24-result.zip", "w", zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(out.rglob("*")):
                    if path.is_file() and not path.name.startswith("."):
                        archive.write(path, path.relative_to(out))
    if status["status"] != "complete":
        raise RuntimeError("FEEDER-24 failed. The results ZIP contains the run log.")


if __name__ == "__main__":
    run_job()
