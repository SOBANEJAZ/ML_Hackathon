"""Build an atomic Colab input ZIP from this checkout and the organizer files."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path


BASE_COMMIT = "c26ca026d826fb5c1881106971370c9b2e0ff089"
COMPONENT_BASE = "6d722a7cd9d0d2cd44c815c3062ab67fb0556e06"
ROOT = Path(__file__).resolve().parents[1]
HISTORY = ("weather", "meter_readings", "shedding_log", "trip_log")


def package(data, output, experiment="joint"):
    reference_commit = COMPONENT_BASE if experiment == "components" else BASE_COMMIT
    output.parent.mkdir(parents=True, exist_ok=True)
    names = ["feeders.csv", "calendar.csv"]
    for sub, files in (("train", (*HISTORY, "task_a_labels")),
                       ("test", (*HISTORY, "task_a_rows", "task_b_rows", "station_supply"))):
        names.extend(f"{sub}/{file}.csv" for file in files)
    files = [ROOT / "feeder24.py", ROOT / "tools/colab_job.py", ROOT / "requirements.txt",
             *sorted((ROOT / "src").glob("*.py")), *sorted((ROOT / "tests").glob("test_*.py"))]
    def published(path):
        return subprocess.check_output(["git", "show", f"{reference_commit}:{path}"], cwd=ROOT)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as sink:
        tmp = Path(sink.name)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
            hashes = {}
            def add(name, content):
                archive.writestr(name, content)
                hashes[name] = hashlib.sha256(content).hexdigest()
            for path in files:
                add(path.relative_to(ROOT).as_posix(), path.read_bytes())
            for name in names:
                add("data/" + name, (data / name).read_bytes())
            add("artifacts/feeder24.npz", published("artifacts/feeder24.npz"))
            reference = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", reference_commit, "src"],
                                                cwd=ROOT, text=True).splitlines()
            for source in ["feeder24.py", *[name for name in reference if name.endswith(".py")]]:
                add("reference/" + source, published(source))
            archive.writestr("input-manifest.json", json.dumps(
                {"experiment": experiment, "baseline_commit": reference_commit, "sha256": hashes}, indent=2) + "\n")
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Ready: {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--experiment", choices=("joint", "components"), default="joint")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name = "codex-feeder24-components-input.zip" if args.experiment == "components" else "codex-feeder24-gpu-input.zip"
    package(args.data, args.output or ROOT.parent / name, args.experiment)
