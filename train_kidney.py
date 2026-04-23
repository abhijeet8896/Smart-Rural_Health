"""
train_kidney.py
Train kidney disease (CKD) risk model with MLflow tracking and model versioning.

Usage:
    python train_kidney.py
    python train_kidney.py --data-version 2
"""
import argparse
import os
import sys

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(__file__))
from utils.model_utils import build_pipeline, next_version, save_pipeline

DISEASE    = "kidney"
TARGET_COL = "classification"
PARAMS     = {"n_estimators": 100, "random_state": 42}


def train(data_version: int = 1):
    csv_path = f"data/kidney_disease_v{data_version}.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.drop(columns=["id"], errors="ignore", inplace=True)
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    df[TARGET_COL] = df[TARGET_COL].replace({"ckd": 1, "notckd": 0, "ckd\t": 1})

    for col in df.select_dtypes(include="object").columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    df = df.apply(pd.to_numeric, errors="coerce")
    df.fillna(df.median(numeric_only=True), inplace=True)

    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_experiment(f"{DISEASE}_experiment")

    with mlflow.start_run():
        mlflow.log_param("data_version", data_version)
        mlflow.log_param("dataset_path", csv_path)
        mlflow.log_param("n_estimators", PARAMS["n_estimators"])
        mlflow.log_param("random_state", PARAMS["random_state"])
        mlflow.log_param("features",     feature_names)

        pipeline = build_pipeline(RandomForestClassifier(**PARAMS))
        pipeline.fit(X_train, y_train)

        acc = accuracy_score(y_test, pipeline.predict(X_test))
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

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
