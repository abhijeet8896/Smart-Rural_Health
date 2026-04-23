"""
train_diabetes.py
Train diabetes risk model with MLflow experiment tracking and model versioning.

Usage:
    python train_diabetes.py                   # uses data/diabetes_v1.csv
    python train_diabetes.py --data-version 2  # uses data/diabetes_v2.csv
"""
import argparse
import os
import sys

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# allow imports from project root
sys.path.insert(0, os.path.dirname(__file__))
from utils.model_utils import build_pipeline, next_version, save_pipeline

DISEASE    = "diabetes"
TARGET_COL = "Outcome"
ZERO_COLS  = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
PARAMS     = {"n_estimators": 100, "random_state": 42}


def train(data_version: int = 1):
    csv_path = f"data/{DISEASE}_v{data_version}.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    # ── Load & clean ──────────────────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    df[ZERO_COLS] = df[ZERO_COLS].replace(0, np.nan)
    df.fillna(df.median(numeric_only=True), inplace=True)

    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── MLflow tracking ───────────────────────────────────────────────────────
    mlflow.set_experiment(f"{DISEASE}_experiment")

    with mlflow.start_run():
        mlflow.log_param("data_version",  data_version)
        mlflow.log_param("dataset_path",  csv_path)
        mlflow.log_param("n_estimators",  PARAMS["n_estimators"])
        mlflow.log_param("random_state",  PARAMS["random_state"])
        mlflow.log_param("features",      feature_names)

        pipeline = build_pipeline(RandomForestClassifier(**PARAMS))
        pipeline.fit(X_train, y_train)

        acc = accuracy_score(y_test, pipeline.predict(X_test))
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        # ── Save versioned file ───────────────────────────────────────────────
        ver  = next_version(f"models/{DISEASE}_model_v*.pkl")
        path = save_pipeline(pipeline, DISEASE, ver)

        mlflow.log_param("model_version", ver)
        mlflow.log_param("model_path",    path)

        print(f"[{DISEASE.title()}] Accuracy: {acc:.4f}  |  Saved → {path}")

    return pipeline, feature_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-version", type=int, default=1)
    args = parser.parse_args()
    train(args.data_version)
