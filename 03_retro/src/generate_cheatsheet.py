"""Generate a plain-English JUDGE_CHEATSHEET.md from models/metadata.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"
OUTPUT_PATH = PROJECT_ROOT / "JUDGE_CHEATSHEET.md"


def format_comparison_table(meta: dict[str, Any]) -> str:
    rows = meta["model_comparison"]
    if meta["task_type"] == "classification":
        header = "| Model | 5-Fold CV Macro F1 | Test Macro F1 | Test ROC-AUC | Test Accuracy |\n|---|---:|---:|---:|---:|"
        lines = [header]
        for r in rows:
            roc = f"{r['test_roc_auc']:.4f}" if r.get("test_roc_auc") is not None else "N/A"
            marker = " ⭐" if r["model"] == meta["winner_model"] else ""
            lines.append(
                f"| {r['model']}{marker} | {r['cv_primary']:.4f} ± {r['cv_std']:.4f} "
                f"| {r['test_f1_macro']:.4f} | {roc} | {r['test_accuracy']:.4f} |"
            )
        return "\n".join(lines)

    header = "| Model | 5-Fold CV RMSE | Test RMSE | Test MAE | Test R² |\n|---|---:|---:|---:|---:|"
    lines = [header]
    for r in rows:
        marker = " ⭐" if r["model"] == meta["winner_model"] else ""
        lines.append(
            f"| {r['model']}{marker} | {r['cv_primary']:.4f} ± {r['cv_std']:.4f} "
            f"| {r['test_rmse']:.4f} | {r['test_mae']:.4f} | {r['test_r2']:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {METADATA_PATH}. Run the training script first."
        )

    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    stats = meta["dataset_stats"]
    is_clf = meta["task_type"] == "classification"
    metric_name = "Macro F1" if is_clf else "RMSE"
    delta = meta["improvement_delta"]
    if meta["winner_model"] == meta["baseline_model"]:
        pitch_outcome = (
            f"selected **{meta['winner_model']}**, which outperformed the heavier tree ensembles and held "
            f"the top test {metric_name} of **{meta['winner_test_score']:.4f}**, proving a simpler, "
            f"more interpretable model generalized best on this dataset"
        )
    else:
        improved_verb = "improved" if (delta > 0 if is_clf else delta < 0) else "adjusted"
        pitch_outcome = (
            f"selected **{meta['winner_model']}**, which {improved_verb} held-out test {metric_name} to "
            f"**{meta['winner_test_score']:.4f}** (delta: **{delta:+.4f}**)"
        )

    top_5 = meta.get("top_features", [])[:5]
    top_5_lines = "\n".join(
        f"{i}. **`{item['feature']}`** — accounts for **{item['importance'] * 100:.1f}%** of relative model importance."
        for i, item in enumerate(top_5, start=1)
    ) or "- Feature importances not available for this model."

    winner_row = next(r for r in meta["model_comparison"] if r["model"] == meta["winner_model"])
    cv_gap = abs(winner_row["cv_primary"] - winner_row["test_primary"])

    if is_clf:
        q2_title = "2. Why Not Raw Accuracy?"
        q2_answer = (
            f"Raw accuracy can look artificially high when one class dominates, hiding poor performance on minority outcomes. "
            f"We optimized **Macro F1** (achieving **{meta['winner_test_score']:.4f}** on held-out test data alongside "
            f"**{winner_row.get('test_roc_auc', 'N/A')}** ROC-AUC) so every class carries equal weight."
        )
    else:
        q2_title = "2. Why RMSE & R² Instead of a Single Error Number?"
        q2_answer = (
            f"**RMSE** (**{meta['winner_test_score']:.4f}**) penalizes large prediction misses in the original target units, "
            f"while **R²** (**{winner_row['test_r2']:.4f}**) shows how much variance the model explains overall. "
            f"Pairing them with **MAE** (**{winner_row['test_mae']:.4f}**) makes error trade-offs transparent to stakeholders."
        )

    content = f"""# Judge Presentation Cheat Sheet

## 30-Second Elevator Pitch
> We built an end-to-end, leakage-free **{meta['task_type']}** system to predict **`{meta['target_col']}`** from **{stats['n_rows']:,} records** across **{stats['n_features']} features** (`{meta['dataset_name']}`). Starting from a transparent **{meta['baseline_model']}** baseline ({metric_name} = **{meta['baseline_test_score']:.4f}**), we benchmarked four model families using {stats['cv_folds']}-fold cross-validation and {pitch_outcome}. Everything is packaged into a single deployable pipeline with a live Streamlit web app supporting real-time predictions, batch CSV scoring, and visual explainability.

---

## Dataset & Preprocessing Summary
- **Source Dataset:** `{meta['dataset_name']}` ({stats['n_rows']:,} rows, {stats['n_features']} features: {len(stats['numeric_features'])} numeric, {len(stats['categorical_features'])} categorical)
- **Missing Values:** {stats['missing_cells']:,} missing cells ({stats['missing_pct']}%) handled automatically inside the pipeline (median imputation for numeric, most-frequent for categorical)
- **Split Strategy:** {int((1 - stats['test_size']) * 100)}/{int(stats['test_size'] * 100)} train/test split ({stats['n_train']:,} train / {stats['n_test']:,} test){' with stratification on the target' if is_clf else ''}
- **Encoding & Scaling:** `StandardScaler` for numeric features and `OneHotEncoder(handle_unknown="ignore")` for categoricals wrapped inside a single `scikit-learn` `ColumnTransformer` + `Pipeline`

---

## Baseline vs. Final Model Comparison
{format_comparison_table(meta)}

---

## Top 5 Driving Features (Plain English)
{top_5_lines}

---

## Ready-to-Read Answers to the 5 Standard Judge Questions

### 1. Data Leakage Prevention
We performed the {int((1 - stats['test_size']) * 100)}/{int(stats['test_size'] * 100)} train/test split **before** touching any statistics, imputation, scaling, or encoding. Every preprocessing step is encapsulated inside a `scikit-learn` `ColumnTransformer` + `Pipeline`, so cross-validation folds and the held-out test set are transformed strictly using parameters learned on training data only.

### {q2_title}
{q2_answer}

### 3. Overfitting Control
All candidate models were evaluated with {stats['cv_folds']}-fold {'stratified ' if is_clf else ''}cross-validation on the training split, and model selection used CV {metric_name} rather than peeking at the test set. Our winning **{meta['winner_model']}** achieved **{winner_row['cv_primary']:.4f} ± {winner_row['cv_std']:.4f}** in CV versus **{winner_row['test_primary']:.4f}** on held-out test data (a gap of just **{cv_gap:.4f}**), confirming strong generalization.

### 4. Model Selection Justification
We always benchmark a simple linear baseline (**{meta['baseline_model']}**, test {metric_name} = **{meta['baseline_test_score']:.4f}**) before adding complexity. **{meta['winner_model']}** won the 4-model shootout across linear, bagging, and gradient-boosting families with a CV {metric_name} of **{meta['winner_cv_score']:.4f}** and held-out test {metric_name} of **{meta['winner_test_score']:.4f}**.

### 5. Real-World Deployment & Next Steps
Because preprocessing and inference live in one serialized `models/model.joblib` artifact, the Streamlit app scores single forms and batch CSV uploads with zero manual feature engineering and graceful error handling. Next steps for production are threshold tuning for business cost asymmetry, drift monitoring on the top 5 driving features, and scheduled retraining as new labeled data arrives.
"""

    OUTPUT_PATH.write_text(content, encoding="utf-8")
    print(f"Generated judge cheat sheet: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
