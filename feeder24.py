"""Command-line entry point for the FEEDER-24 control-room MVP."""

import argparse
from pathlib import Path

from src.operation import predict
from src.training import train


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Forecast feeder demand, trip risk and station shedding.")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("predict", help="Run saved models and export all three CSVs.")
    p.add_argument("--test", type=Path, required=True, help="Folder with the organizers' test CSVs.")
    p.add_argument("--model", type=Path, default=root / "artifacts/feeder24.npz")
    p.add_argument("--out", type=Path, default=Path("submissions"))
    p.add_argument("--station", help="Grid station to show in the report, e.g. GS1.")
    p.add_argument("--date", help="Target day to show, in YYYY-MM-DD format.")
    p.add_argument("--window", help="Window ID to show when two windows share a date.")
    t = commands.add_parser("train", help="Train, validate and save a new model.")
    t.add_argument("--data", type=Path, required=True, help="Folder containing train, feeders.csv and calendar.csv.")
    t.add_argument("--model", type=Path, default=root / "artifacts/feeder24.npz")
    t.add_argument("--validation", type=Path, default=root / "artifacts/validation.json")
    o = commands.add_parser("optimize", help="Compare challengers and confirm a frozen recipe.")
    o.add_argument("--data", type=Path, required=True)
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--device", choices=("GPU", "CPU"), default="GPU")
    o.add_argument("--baseline-model", type=Path, default=root / "artifacts/feeder24.npz")
    o.add_argument("--reference-cli", type=Path, help="Published CLI for CPU timing.")
    r = commands.add_parser("refine", help="Validate trip, demand and schedule changes independently.")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--device", choices=("GPU", "CPU"), default="GPU")
    r.add_argument("--baseline-model", type=Path, default=root / "artifacts/feeder24.npz")
    r.add_argument("--reference-cli", type=Path, default=root / "reference/feeder24.py")
    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args.data, args.model, args.validation)
        elif args.command == "optimize":
            from src.optimization import optimize
            ref = root / "reference/feeder24.py"
            optimize(args.data, args.out, args.baseline_model, args.device,
                     args.reference_cli or (ref if ref.is_file() else None))
        elif args.command == "refine":
            from src.selection import refine
            if not args.reference_cli.is_file():
                raise ValueError("Provide the incumbent feeder24.py using --reference-cli for the paired speed test")
            refine(args.data, args.out, args.baseline_model, args.device, args.reference_cli)
        else:
            predict(args.test, args.model, args.out, args.station, args.date, args.window)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"feeder24: {error}\n")


if __name__ == "__main__":
    main()
