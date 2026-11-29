"""Leakage-free tabular ML training & model comparison pipeline.

Supports both classification and regression via the top-level CONFIG block.
Saves fitted end-to-end Pipeline, rich metadata.json, and diagnostic PNG plots
to the project's models/ directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

# ==============================================================================
# CONFIG — Update these values for your competition dataset
# ==============================================================================
DATA_PATH = "../../datasets/demo_churn.csv"  # Relative to project root (or absolute path)
TARGET_COL = "churn"
DROP_COLS: list[str] = ["customer_id"]       # e.g. ["customer_id", "timestamp"]
TASK_TYPE = "classification"                 # "classification" or "regression"
TEST_SIZE = 0.20
CV_FOLDS = 5
RANDOM_STATE = 42
XGB_DEVICE = "cpu"                   # Switch to "cuda" to train XGBoost on GPU
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def resolve_data_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return path


def normalize_categoricals(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    """Convert string/extension categorical columns to object with np.nan for sklearn safety."""
    df = df.copy()
    for col in cat_cols:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("No usable feature columns remain after dropping DROP_COLS.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_candidate_models(task_type: str, n_classes: int | None = None) -> dict[str, Any]:
    if task_type == "classification":
        eval_metric = "logloss" if (n_classes or 2) == 2 else "mlogloss"
        return {
            "Baseline (LogisticRegression)": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                learning_rate=0.08,
                max_depth=5,
                tree_method="hist",
                device=XGB_DEVICE,
                eval_metric=eval_metric,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=200,
                learning_rate=0.08,
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=-1,
            ),
        }

    if task_type == "regression":
        return {
            "Baseline (Ridge)": Ridge(alpha=1.0),
            "RandomForest": RandomForestRegressor(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "XGBoost": XGBRegressor(
                n_estimators=200,
                learning_rate=0.08,
                max_depth=5,
                tree_method="hist",
                device=XGB_DEVICE,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=200,
                learning_rate=0.08,
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=-1,
            ),
        }

    raise ValueError(f"Unsupported TASK_TYPE: {task_type!r}. Use 'classification' or 'regression'.")


def extract_feature_schema(
    X_train: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> list[dict[str, Any]]:
    schema: list[dict[str, Any]] = []
    for col in X_train.columns:
        series = X_train[col]
        missing_count = int(series.isna().sum())
        if col in num_cols:
            clean = series.dropna()
            is_int = bool(pd.api.types.is_integer_dtype(series) or (len(clean) > 0 and (clean % 1 == 0).all()))
            schema.append(
                {
                    "name": col,
                    "type": "numeric",
                    "is_integer": is_int,
                    "min": round(float(clean.min()), 4) if len(clean) else 0.0,
                    "max": round(float(clean.max()), 4) if len(clean) else 100.0,
                    "median": round(float(clean.median()), 4) if len(clean) else 0.0,
                    "missing_count": missing_count,
                }
            )
        elif col in cat_cols:
            clean = series.dropna().astype(str)
            value_counts = clean.value_counts()
            top_cats = value_counts.head(50).index.tolist()
            mode_val = top_cats[0] if top_cats else ""
            schema.append(
                {
                    "name": col,
                    "type": "categorical",
                    "categories": top_cats,
                    "mode": mode_val,
                    "n_unique": int(clean.nunique()),
                    "missing_count": missing_count,
                }
            )
    return schema


def extract_top_importances(pipeline: Pipeline, top_n: int = 15) -> list[dict[str, Any]]:
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    raw_names = preprocessor.get_feature_names_out()
    clean_names = [name.split("__", 1)[-1] for name in raw_names]

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return []

    total = importances.sum()
    norm_importances = importances / total if total > 0 else importances

    order = np.argsort(norm_importances)[::-1][:top_n]
    return [
        {"feature": str(clean_names[i]), "importance": round(float(norm_importances[i]), 6)}
        for i in order
    ]


def save_eval_plot(
    task_type: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    winner_name: str,
    output_path: Path,
    classes: list[Any] | None = None,
) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6.5, 5.2))

    if task_type == "classification":
        labels = [str(c) for c in (classes or sorted(np.unique(y_test)))]
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_title(f"Confusion Matrix — {winner_name}")
    else:
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        ax.scatter(y_test, y_pred, alpha=0.65, edgecolors="white", linewidth=0.5)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "--", color="crimson", linewidth=1.5, label="Ideal (y = x)")
        ax.set_xlabel("Actual Value")
        ax.set_ylabel("Predicted Value")
        ax.set_title(f"Actual vs. Predicted — {winner_name}\n(RMSE={rmse:.3f}, R²={r2:.3f})")
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance_plot(
    top_features: list[dict[str, Any]],
    winner_name: str,
    output_path: Path,
) -> None:
    top_10 = top_features[:10]
    if not top_10:
        return

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    names = [item["feature"] for item in reversed(top_10)]
    values = [item["importance"] * 100 for item in reversed(top_10)]

    bars = ax.barh(names, values, color="#2563EB")
    ax.set_xlabel("Relative Importance (%)")
    ax.set_title(f"Top 10 Driving Features — {winner_name}")
    for bar, val in zip(bars, values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(values) * 1.18 if values else 1.0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    data_path = resolve_data_path(DATA_PATH)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(data_path) if data_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(data_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"TARGET_COL '{TARGET_COL}' not found in dataset.")

    # Drop rows with missing target before any split
    before_rows = len(df)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    dropped_target_na = before_rows - len(df)
    if dropped_target_na:
        print(f"Dropped {dropped_target_na} rows with missing target '{TARGET_COL}'.")

    cols_to_drop = [c for c in DROP_COLS if c in df.columns and c != TARGET_COL]
    X = df.drop(columns=[TARGET_COL] + cols_to_drop)
    y_raw = df[TARGET_COL]

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    X = normalize_categoricals(X, cat_cols)

    classes: list[Any] | None = None
    if TASK_TYPE == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        classes = [c.item() if hasattr(c, "item") else c for c in le.classes_]
        stratify_arg = y
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        primary_metric = "f1_macro"
        higher_is_better = True
    else:
        y = y_raw.astype(float).to_numpy()
        stratify_arg = None
        cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        primary_metric = "rmse"
        higher_is_better = False

    # STRICT ANTI-LEAKAGE: Split BEFORE any fitting/imputation/scaling/encoding
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_arg,
    )

    candidates = get_candidate_models(TASK_TYPE, n_classes=len(classes) if classes else None)
    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    print("=" * 72)
    print(f"TRAINING PIPELINE | Task: {TASK_TYPE} | Target: {TARGET_COL}")
    print(f"Dataset: {data_path.name} ({len(df):,} rows, {X.shape[1]} features)")
    print(f"Split  : {len(X_train):,} train / {len(X_test):,} test ({CV_FOLDS}-fold CV)")
    print("=" * 72)

    for model_name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(num_cols, cat_cols)),
                ("model", estimator),
            ]
        )

        if TASK_TYPE == "classification":
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            test_f1 = float(f1_score(y_test, y_pred, average="macro"))
            test_acc = float(accuracy_score(y_test, y_pred))
            test_roc_auc: float | None = None
            if hasattr(pipe, "predict_proba"):
                y_prob = pipe.predict_proba(X_test)
                if len(classes or []) == 2:
                    test_roc_auc = float(roc_auc_score(y_test, y_prob[:, 1]))
                else:
                    test_roc_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))

            row = {
                "model": model_name,
                "cv_primary": round(float(cv_scores.mean()), 4),
                "cv_std": round(float(cv_scores.std()), 4),
                "test_primary": round(test_f1, 4),
                "test_f1_macro": round(test_f1, 4),
                "test_accuracy": round(test_acc, 4),
                "test_roc_auc": round(test_roc_auc, 4) if test_roc_auc is not None else None,
            }
            print(
                f"  {model_name:<30} | CV F1: {row['cv_primary']:.4f} (+/- {row['cv_std']:.4f}) "
                f"| Test F1: {test_f1:.4f} | ROC-AUC: {row['test_roc_auc']}"
            )
        else:
            cv_neg_rmse = cross_val_score(
                pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
            )
            cv_rmse = -cv_neg_rmse
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            test_rmse = float(root_mean_squared_error(y_test, y_pred))
            test_mae = float(mean_absolute_error(y_test, y_pred))
            test_r2 = float(r2_score(y_test, y_pred))

            row = {
                "model": model_name,
                "cv_primary": round(float(cv_rmse.mean()), 4),
                "cv_std": round(float(cv_rmse.std()), 4),
                "test_primary": round(test_rmse, 4),
                "test_rmse": round(test_rmse, 4),
                "test_mae": round(test_mae, 4),
                "test_r2": round(test_r2, 4),
            }
            print(
                f"  {model_name:<30} | CV RMSE: {row['cv_primary']:.4f} (+/- {row['cv_std']:.4f}) "
                f"| Test RMSE: {test_rmse:.4f} | R²: {test_r2:.4f}"
            )

        results.append(row)
        fitted_pipelines[model_name] = pipe

    # Select winner using CV primary metric (prevents test-set selection leakage)
    if higher_is_better:
        winner_row = max(results, key=lambda r: r["cv_primary"])
    else:
        winner_row = min(results, key=lambda r: r["cv_primary"])

    baseline_row = results[0]
    winner_name = winner_row["model"]
    winner_pipe = fitted_pipelines[winner_name]
    y_test_pred = winner_pipe.predict(X_test)

    delta = round(winner_row["test_primary"] - baseline_row["test_primary"], 4)
    top_features = extract_top_importances(winner_pipe, top_n=15)

    # Save artifacts
    model_path = MODELS_DIR / "model.joblib"
    metadata_path = MODELS_DIR / "metadata.json"
    eval_plot_path = MODELS_DIR / "eval_plot.png"
    fi_plot_path = MODELS_DIR / "feature_importance.png"

    joblib.dump(winner_pipe, model_path)
    save_eval_plot(TASK_TYPE, y_test, y_test_pred, winner_name, eval_plot_path, classes=classes)
    save_feature_importance_plot(top_features, winner_name, fi_plot_path)

    total_cells = max(X.shape[0] * X.shape[1], 1)
    missing_cells = int(X.isna().sum().sum())

    metadata = {
        "dataset_name": data_path.name,
        "task_type": TASK_TYPE,
        "target_col": TARGET_COL,
        "drop_cols": cols_to_drop,
        "classes": classes,
        "primary_metric": primary_metric,
        "higher_is_better": higher_is_better,
        "baseline_model": baseline_row["model"],
        "winner_model": winner_name,
        "baseline_cv_score": baseline_row["cv_primary"],
        "winner_cv_score": winner_row["cv_primary"],
        "baseline_test_score": baseline_row["test_primary"],
        "winner_test_score": winner_row["test_primary"],
        "improvement_delta": delta,
        "dataset_stats": {
            "n_rows": int(len(df)),
            "n_features": int(X.shape[1]),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "missing_cells": missing_cells,
            "missing_pct": round((missing_cells / total_cells) * 100, 2),
            "numeric_features": num_cols,
            "categorical_features": cat_cols,
        },
        "feature_schema": extract_feature_schema(X_train, num_cols, cat_cols),
        "model_comparison": results,
        "top_features": top_features,
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("-" * 72)
    print(f"WINNER MODEL : {winner_name}")
    print(f"Saved model  : {model_path}")
    print(f"Saved meta   : {metadata_path}")
    print(f"Saved plots  : {eval_plot_path.name}, {fi_plot_path.name}")
    print("=" * 72)


if __name__ == "__main__":
    main()
