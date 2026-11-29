"""Quick CLI Exploratory Data Analysis for tabular hackathon datasets.

Usage:
    python eda_quickcheck.py --data path/to/data.csv --target target_col
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def detect_id_or_high_card_cols(df: pd.DataFrame, target: str) -> list[tuple[str, str]]:
    """Return (column, reason) pairs for likely ID or high-cardinality columns."""
    flagged: list[tuple[str, str]] = []
    n_rows = len(df)

    for col in df.columns:
        if col == target:
            continue
        series = df[col]
        n_unique = series.nunique(dropna=True)
        unique_ratio = n_unique / max(n_rows, 1)
        lower_name = col.lower()
        reasons: list[str] = []

        if (
            lower_name in {"id", "uuid", "index", "row_id"}
            or lower_name.endswith("_id")
            or lower_name.startswith("id_")
        ):
            reasons.append("ID-like column name")

        is_float = pd.api.types.is_float_dtype(series)
        if not is_float and n_rows >= 20 and unique_ratio >= 0.90:
            reasons.append(f"near-unique ({n_unique}/{n_rows} = {unique_ratio:.0%})")
        elif not pd.api.types.is_numeric_dtype(series) and n_unique > 30:
            reasons.append(f"high-cardinality categorical ({n_unique} unique)")

        if reasons:
            flagged.append((col, "; ".join(reasons)))

    return flagged


def infer_task_type(series: pd.Series) -> str:
    """Heuristically suggest 'classification' or 'regression'."""
    clean = series.dropna()
    if not pd.api.types.is_numeric_dtype(clean) or pd.api.types.is_bool_dtype(clean):
        return "classification"
    n_unique = clean.nunique()
    is_int_like = pd.api.types.is_integer_dtype(clean) or (clean % 1 == 0).all()
    if n_unique <= 15 and is_int_like:
        return "classification"
    return "regression"


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick EDA check for a tabular CSV dataset.")
    parser.add_argument("--data", required=True, help="Path to CSV (or Excel) dataset.")
    parser.add_argument("--target", required=True, help="Name of the target column.")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path.resolve()}")

    df = pd.read_excel(data_path) if data_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(data_path)

    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found. Available: {list(df.columns)}")

    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print("=" * 70)
    print(f"EDA QUICKCHECK: {data_path.name}")
    print("=" * 70)
    print(f"Shape       : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Memory Size : {mem_mb:.2f} MB")
    print(f"Duplicates  : {df.duplicated().sum():,} rows")

    print("\n[1] Columns, Data Types & Missing Values")
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_%": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(dropna=True),
        }
    )
    print(summary.to_string())

    print("\n[2] Likely ID / High-Cardinality Columns to Consider Dropping")
    flagged = detect_id_or_high_card_cols(df, args.target)
    if flagged:
        for col, reason in flagged:
            print(f"  - {col}: {reason}")
    else:
        print("  None detected.")

    target_series = df[args.target]
    task_type = infer_task_type(target_series)

    print(f"\n[3] Target Summary ('{args.target}')")
    target_missing = int(target_series.isna().sum())
    if target_missing > 0:
        print(f"  WARNING: {target_missing} missing target values (will be dropped before training).")

    if task_type == "classification":
        counts = target_series.value_counts(dropna=True)
        pcts = (target_series.value_counts(normalize=True, dropna=True) * 100).round(2)
        for cls, cnt in counts.items():
            print(f"  Class {str(cls):<18}: {cnt:>6,} ({pcts[cls]:>5.2f}%)")
        imbalance_ratio = counts.max() / max(counts.min(), 1)
        print(f"  Imbalance Ratio    : {imbalance_ratio:.2f}:1")

        n_classes = len(counts)
        if imbalance_ratio >= 1.5:
            rec_metric = "Macro F1 + ROC-AUC" if n_classes == 2 else "Macro F1"
            note = "Dataset is imbalanced — do NOT rely on raw accuracy."
        else:
            rec_metric = "Macro F1 (secondary: ROC-AUC & Accuracy)" if n_classes == 2 else "Macro F1"
            note = "Classes are fairly balanced; Macro F1 remains safest."
    else:
        clean = target_series.dropna()
        skew = float(clean.skew())
        print(f"  Min    : {clean.min():.4f}")
        print(f"  Median : {clean.median():.4f}")
        print(f"  Mean   : {clean.mean():.4f}")
        print(f"  Max    : {clean.max():.4f}")
        print(f"  Std    : {clean.std():.4f}")
        print(f"  Skew   : {skew:.4f}")
        rec_metric = "RMSE + R2 (also inspect MAE due to skew)" if abs(skew) > 1.0 else "RMSE + R2"
        note = "Target is continuous."

    print("\n[4] Recommendation")
    print(f"  Suggested TASK_TYPE      : {task_type}")
    print(f"  Recommended Metric       : {rec_metric}")
    print(f"  Notes                    : {note}")
    print("=" * 70)


if __name__ == "__main__":
    main()
