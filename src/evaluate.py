"""Evaluate the saved model against a training-only median baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import MODEL_FEATURE_COLUMNS, TARGET_COLUMN
from train import load_processed_data, split_chronologically


def regression_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE and R² for one prediction vector."""

    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions)),
    }


def fit_format_median_baseline(train_data: pd.DataFrame) -> tuple[pd.Series, float]:
    """Fit the duration median by format using training data only."""

    medians = train_data.groupby("match_format")[TARGET_COLUMN].median()
    global_median = float(train_data[TARGET_COLUMN].median())
    return medians, global_median


def predict_format_median_baseline(
    data: pd.DataFrame, medians: pd.Series, global_median: float
) -> np.ndarray:
    """Predict a format median, with a global fallback for unseen formats."""

    return (
        data["match_format"]
        .map(medians)
        .fillna(global_median)
        .to_numpy(dtype=float)
    )


def evaluate_splits(
    pipeline: Any, splits: dict[str, pd.DataFrame]
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate model and baseline on validation and test periods."""

    medians, global_median = fit_format_median_baseline(splits["train"])
    results: dict[str, dict[str, dict[str, float]]] = {}
    for split_name in ("validation", "test"):
        data = splits[split_name]
        model_predictions = pipeline.predict(data[MODEL_FEATURE_COLUMNS])
        baseline_predictions = predict_format_median_baseline(
            data, medians, global_median
        )
        results[split_name] = {
            "random_forest": regression_metrics(
                data[TARGET_COLUMN], model_predictions
            ),
            "median_by_format": regression_metrics(
                data[TARGET_COLUMN], baseline_predictions
            ),
        }
    return results


def main() -> None:
    """CLI entry point for persisted-model evaluation."""

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-path",
        type=Path,
        default=root / "data" / "processed" / "matches_features.csv",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=root / "models" / "tennistime_rf_pipeline.joblib",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=root / "models" / "evaluation_metrics.json",
    )
    args = parser.parse_args()

    frame = load_processed_data(args.processed_path)
    splits = split_chronologically(frame)
    pipeline = joblib.load(args.model_path)
    results = evaluate_splits(pipeline, splits)

    output: dict[str, Any] = {
        "split_sizes": {name: len(data) for name, data in splits.items()},
        "metrics": results,
    }
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    for split_name, model_results in results.items():
        print(f"\n{split_name}")
        for model_name, metrics in model_results.items():
            print(
                f"  {model_name}: "
                f"MAE={metrics['MAE']:.3f} | "
                f"RMSE={metrics['RMSE']:.3f} | "
                f"R2={metrics['R2']:.3f}"
            )
    print(f"\nmétriques sauvegardées: {args.metrics_path}")


if __name__ == "__main__":
    main()
