"""
train_all.py
Retrain all four disease models. Supports dataset version selection.

Usage:
    python train_all.py                    # all models, data version 1
    python train_all.py --data-version 2   # all models, data version 2
    python train_all.py --disease diabetes --data-version 2  # single model
"""
import argparse
import sys
import traceback

from train_diabetes import train as train_diabetes
from train_heart    import train as train_heart
from train_kidney   import train as train_kidney
from train_liver    import train as train_liver

TRAINERS = {
    "diabetes": train_diabetes,
    "heart":    train_heart,
    "kidney":   train_kidney,
    "liver":    train_liver,
}


def main():
    parser = argparse.ArgumentParser(description="Retrain health risk models")
    parser.add_argument(
        "--data-version", type=int, default=1,
        help="Dataset version to use (e.g. 1 → data/diabetes_v1.csv)"
    )
    parser.add_argument(
        "--disease", type=str, default=None,
        choices=list(TRAINERS.keys()),
        help="Train a single disease model (omit to train all)"
    )
    args = parser.parse_args()

    targets = [args.disease] if args.disease else list(TRAINERS.keys())

    print(f"=== Training models  |  data version: v{args.data_version} ===\n")
    results = {}
    for disease in targets:
        try:
            TRAINERS[disease](args.data_version)
            results[disease] = "OK"
        except FileNotFoundError as e:
            print(f"  [SKIP] {disease}: {e}")
            results[disease] = "SKIPPED"
        except Exception:
            traceback.print_exc()
            results[disease] = "FAILED"

    print("\n── Summary ──────────────────────────")
    for d, status in results.items():
        print(f"  {d:<10} {status}")
    print("─────────────────────────────────────")

    if any(v == "FAILED" for v in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
