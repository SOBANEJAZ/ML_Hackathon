"""Build the standalone hybrid code and submission archives from the verified official run."""
import argparse
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
OUTPUTS = tuple(f"submission_{task}.csv" for task in "abc")


def store(archive, name, source):
    info = ZipInfo(name, (2026, 11, 28, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    # Reading one file at a time avoids retaining all ensemble weights in memory.
    with source.open("rb") as stream, archive.open(info, "w") as member:
        shutil.copyfileobj(stream, member)


def write_submission(path, official):
    with ZipFile(path, "w") as submission:
        for name in OUTPUTS:
            store(submission, name, official / name)


def build_submission(official, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp) / "hybrid-submission.zip"
        write_submission(stage, official)
        with ZipFile(stage) as archive:
            if tuple(archive.namelist()) != OUTPUTS or archive.testzip():
                raise ValueError("Submission archive failed integrity check")
        os.replace(stage, destination / stage.name)


def build(official, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in (*OUTPUTS, "dashboard.html"):
        if not (official / name).is_file():
            raise FileNotFoundError(official / name)
    for name in ("README.md", "MODEL_CARD.md", "risk.py", "power.py", "predict.py", "combine.py"):
        if not (HERE / name).is_file():
            raise FileNotFoundError(HERE / name)

    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        with ZipFile(stage / "hybrid-code.zip", "w") as code:
            for path in sorted(HERE.iterdir()):
                if path.is_file() and path.suffix in {".py", ".md", ".json", ".npz"}:
                    store(code, path.name, path)
            for folder in ("components", "validation"):
                for path in sorted((HERE / folder).rglob("*")):
                    if path.is_file() and "__pycache__" not in path.parts:
                        store(code, path.relative_to(HERE).as_posix(), path)
            for name in (*OUTPUTS, "dashboard.html"):
                store(code, "submissions/" + name, official / name)
        write_submission(stage / "hybrid-submission.zip", official)
        sums = []
        for path in sorted(stage.glob("*.zip")):
            with ZipFile(path) as archive:
                if archive.testzip() or len(archive.namelist()) != len(set(archive.namelist())):
                    raise ValueError(f"Archive failed integrity check: {path.name}")
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            sums.append(f"{digest}  {path.name}\n")
            os.replace(path, destination / path.name)
        (stage / "HYBRID_SHA256SUMS").write_text("".join(sums), encoding="utf-8")
        os.replace(stage / "HYBRID_SHA256SUMS", destination / "HYBRID_SHA256SUMS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, default=LAB / "runs/candidate/hybrid/official")
    parser.add_argument("--out", type=Path, default=LAB / "releases")
    parser.add_argument("--submission-only", action="store_true", help="Only build the upload CSV bundle.")
    args = parser.parse_args()
    if args.submission_only:
        build_submission(args.official, args.out)
    else:
        build(args.official, args.out)
