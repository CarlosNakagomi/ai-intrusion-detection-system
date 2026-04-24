from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from generate_synthetic_dataset import generate_synthetic_dataset


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "data" / "processed" / "synthetic_intrusion_detection.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest.joblib"
METRICS_PATH = BASE_DIR / "outputs" / "metrics" / "model_metrics.json"
CONFUSION_PATH = BASE_DIR / "outputs" / "metrics" / "confusion_matrix.csv"
IMPORTANCE_PATH = BASE_DIR / "outputs" / "metrics" / "feature_importance.csv"


def ensure_dataset_exists() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        df = generate_synthetic_dataset()
        df.to_csv(DATASET_PATH, index=False)
        return df
    return pd.read_csv(DATASET_PATH)


def train_demo_pipeline(df: pd.DataFrame) -> tuple[Pipeline, dict, pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    if "label" not in df.columns:
        raise ValueError("Dataset must include a `label` column.")

    X = df.drop(columns=["label", "attack_type"], errors="ignore")
    y = df["label"]

    categorical_cols = [col for col in ["protocol_type", "service", "flag"] if col in X.columns]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("numeric", "passthrough", numeric_cols),
        ],
        remainder="drop",
    )

    model = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    if hasattr(pipeline, "predict_proba"):
        y_scores = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_scores))
    else:
        y_scores = None
        roc_auc = None

    metrics = {
        "data_type": "synthetic_demo",
        "model": "RandomForestClassifier",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["Normal (0)", "Intrusion (1)"],
            zero_division=0,
            output_dict=True,
        ),
        "note": "SYNTHETIC DEMO RESULTS ONLY - not validated on real-world production data.",
    }

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    confusion_df = pd.DataFrame(
        cm,
        index=["actual_normal_0", "actual_intrusion_1"],
        columns=["pred_normal_0", "pred_intrusion_1"],
    )

    preprocessor_fitted = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor_fitted.get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return pipeline, metrics, confusion_df, importance_df


def save_artifacts(
    pipeline: Pipeline, metrics: dict, confusion_df: pd.DataFrame, importance_df: pd.DataFrame
) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    confusion_df.to_csv(CONFUSION_PATH, index=True)
    importance_df.to_csv(IMPORTANCE_PATH, index=False)


def main() -> None:
    df = ensure_dataset_exists()
    pipeline, metrics, confusion_df, importance_df = train_demo_pipeline(df)
    save_artifacts(pipeline, metrics, confusion_df, importance_df)

    print("SYNTHETIC demo model training complete.")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Model saved: {MODEL_PATH}")
    print(f"Metrics saved: {METRICS_PATH}")
    print(f"Confusion matrix saved: {CONFUSION_PATH}")
    print(f"Feature importance saved: {IMPORTANCE_PATH}")
    print(
        "Core metrics:",
        {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
        },
    )


if __name__ == "__main__":
    main()
