"""Extract the active inference files from the three benchmarked release archives."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
MODULES = {
    "agy": {"__init__", "predict", "features", "clean", "optimize_c", "simulator", "nn_models"},
    "codex": {"__init__", "operation", "training", "inputs", "risk", "demand", "planner",
              "portable", "evaluation", "challengers", "dashboard", "station_view"},
    "retro": {"predict_folder", "cleaning", "features", "optimize_c", "replay_task_c"},
}


def required_member(model, filename):
    path = Path(filename)
    if path.parts[0] in {"models", "artifacts"}:
        # Development metric reports are in the component model cards.
        return path.name not in {"task_a_metrics.json", "task_b_metrics.json"}
    if path.parts[:2] == ("src", "upgrades"):
        return path.name not in {"train_risk.py", "train_demand_upgrade.py"}
    if path.parts[0] == "src" and len(path.parts) == 2:
        return path.stem in MODULES[model]
    return filename in {"requirements.txt", "MODEL_CARD.md", "LICENSE", "LICENSE.md", "NOTICE", "feeder24.py"}


def stage(releases, destination):
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for model in MODULES:
        source = releases / f"{model}-code.zip"
        with source.open("rb") as handle:
            records.append(f"{hashlib.file_digest(handle, 'sha256').hexdigest()}  {source.name}\n")
        with ZipFile(source) as archive:
            for member in archive.namelist():
                if required_member(model, member):
                    archive.extract(member, destination / model)
    (destination / "SOURCE_SHA256SUMS").write_text("".join(records), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--releases", type=Path, default=HERE.parent / "releases")
    parser.add_argument("--out", type=Path, default=HERE / "components")
    args = parser.parse_args()
    stage(args.releases, args.out)
