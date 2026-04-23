"""
utils/model_utils.py
Shared helpers for building sklearn Pipelines and resolving versioned files.
"""
import os
import glob
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(classifier):
    """Return a sklearn Pipeline: scaler → classifier."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    classifier),
    ])


def latest_version(pattern: str) -> int:
    """
    Given a glob pattern like 'models/diabetes_model_v*.pkl',
    return the highest version number found (0 if none).
    """
    files = glob.glob(pattern)
    if not files:
        return 0
    versions = []
    for f in files:
        base = os.path.basename(f)
        # extract the number between '_v' and '.pkl'
        try:
            num = int(base.split("_v")[-1].replace(".pkl", ""))
            versions.append(num)
        except ValueError:
            pass
    return max(versions) if versions else 0


def next_version(pattern: str) -> int:
    """Return latest_version + 1."""
    return latest_version(pattern) + 1


def save_pipeline(pipeline, disease: str, version: int):
    """Save a pipeline to models/<disease>_model_v<version>.pkl"""
    os.makedirs("models", exist_ok=True)
    path = f"models/{disease}_model_v{version}.pkl"
    joblib.dump(pipeline, path)
    return path


def load_latest_pipeline(disease: str):
    """Load the highest-version pipeline for a disease. Returns (pipeline, version) or (None, 0)."""
    pattern = f"models/{disease}_model_v*.pkl"
    ver = latest_version(pattern)
    if ver == 0:
        return None, 0
    path = f"models/{disease}_model_v{ver}.pkl"
    return joblib.load(path), ver
