"""Train and persist the TennisTime AI Random Forest pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from preprocessing import MODEL_FEATURE_COLUMNS, TARGET_COLUMN, TIME_SPLIT_COLUMN


CATEGORICAL_FEATURES = [
    "surface",
    "tournament_category",
    "competition_round",
    "match_format",
]
NUMERIC_FEATURES = [
    column for column in MODEL_FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES
]


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Create a deterministic preprocessing + RandomForest pipeline."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    regressor = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", regressor)]
    )


def load_processed_data(processed_path: Path) -> pd.DataFrame:
    """Load the processed table and verify the training schema."""

    frame = pd.read_csv(processed_path)
    required = {TIME_SPLIT_COLUMN, TARGET_COLUMN, *MODEL_FEATURE_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {processed_path}: {sorted(missing)}")
    return frame


def split_chronologically(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split exactly into train 2015-2022, validation 2023 and test 2024."""

    year = pd.to_numeric(frame[TIME_SPLIT_COLUMN], errors="coerce")
    splits = {
        "train": frame.loc[year.between(2015, 2022)].copy(),
        "validation": frame.loc[year.eq(2023)].copy(),
        "test": frame.loc[year.eq(2024)].copy(),
    }
    empty = [name for name, data in splits.items() if data.empty]
    if empty:
        raise ValueError(f"Split chronologique vide: {empty}")
    return splits


def train_pipeline(train_data: pd.DataFrame, random_state: int = 42) -> Pipeline:
    """Fit the full pipeline using only the training period."""

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(train_data[MODEL_FEATURE_COLUMNS], train_data[TARGET_COLUMN])
    return pipeline


def main() -> None:
    """CLI entry point for training and model persistence."""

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
    args = parser.parse_args()

    frame = load_processed_data(args.processed_path)
    splits = split_chronologically(frame)
    pipeline = train_pipeline(splits["train"])
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_path)

    print(f"pipeline sauvegardé: {args.model_path}")
    for name, data in splits.items():
        print(f"{name}: {len(data):,} matchs")


if __name__ == "__main__":
    main()
