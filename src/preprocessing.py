"""Clean ATP matches and build leakage-safe, player-order-invariant features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


RAW_REQUIRED_COLUMNS = {
    "surface",
    "tourney_level",
    "tourney_date",
    "score",
    "best_of",
    "round",
    "minutes",
    "winner_age",
    "loser_age",
    "winner_ht",
    "loser_ht",
    "winner_rank",
    "loser_rank",
}

MODEL_FEATURE_COLUMNS = [
    "surface",
    "tournament_category",
    "competition_round",
    "match_format",
    "ranking_abs_diff",
    "ranking_mean",
    "age_abs_diff",
    "age_mean",
    "height_abs_diff",
    "height_mean",
]
TARGET_COLUMN = "minutes"
TIME_SPLIT_COLUMN = "year"

NUMERIC_PLAYER_COLUMNS = [
    "winner_age",
    "loser_age",
    "winner_ht",
    "loser_ht",
    "winner_rank",
    "loser_rank",
    "best_of",
]
PLAYER_COLUMN_PAIRS = [
    ("winner_age", "loser_age"),
    ("winner_ht", "loser_ht"),
    ("winner_rank", "loser_rank"),
]

INVALID_SCORE_PATTERN = r"RET|W/?O|WALKOVER|ABANDON|ABN|ABD|DEFAULT|DEF"


def load_raw_matches(raw_dir: Path) -> pd.DataFrame:
    """Load all yearly CSV files and verify their required source columns."""

    paths = sorted(raw_dir.glob("atp_matches_*.csv"))
    if not paths:
        raise FileNotFoundError(f"Aucun CSV ATP trouvé dans {raw_dir}")

    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path, low_memory=False)
        missing = RAW_REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} ne contient pas les colonnes: {sorted(missing)}")
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build only pre-match features, symmetrically for the two players.

    Winner/loser labels are not used as features. Every player-specific input is
    represented by a mean or an absolute difference, so swapping both players
    leaves the feature vector unchanged.
    """

    winner_rank = pd.to_numeric(matches["winner_rank"], errors="coerce")
    loser_rank = pd.to_numeric(matches["loser_rank"], errors="coerce")
    winner_age = pd.to_numeric(matches["winner_age"], errors="coerce")
    loser_age = pd.to_numeric(matches["loser_age"], errors="coerce")
    winner_height = pd.to_numeric(matches["winner_ht"], errors="coerce")
    loser_height = pd.to_numeric(matches["loser_ht"], errors="coerce")
    best_of = pd.to_numeric(matches["best_of"], errors="coerce")

    tourney_date = pd.to_datetime(
        matches["tourney_date"].astype("string"), format="%Y%m%d", errors="coerce"
    )

    return pd.DataFrame(
        {
            "year": tourney_date.dt.year.astype("Int64"),
            "surface": matches["surface"].astype("string"),
            "tournament_category": matches["tourney_level"].astype("string"),
            "competition_round": matches["round"].astype("string"),
            "match_format": "best_of_" + best_of.round().astype("Int64").astype("string"),
            "ranking_abs_diff": (winner_rank - loser_rank).abs(),
            "ranking_mean": (winner_rank + loser_rank) / 2,
            "age_abs_diff": (winner_age - loser_age).abs(),
            "age_mean": (winner_age + loser_age) / 2,
            "height_abs_diff": (winner_height - loser_height).abs(),
            "height_mean": (winner_height + loser_height) / 2,
            "minutes": pd.to_numeric(matches["minutes"], errors="coerce"),
        }
    )


def _validate_player_order_invariance(matches: pd.DataFrame) -> None:
    """Raise if swapping player columns changes any model feature."""

    swapped = matches.copy()
    for left, right in PLAYER_COLUMN_PAIRS:
        swapped[left] = matches[right]
        swapped[right] = matches[left]

    original_features = build_features(matches)[MODEL_FEATURE_COLUMNS]
    swapped_features = build_features(swapped)[MODEL_FEATURE_COLUMNS]

    for column in MODEL_FEATURE_COLUMNS:
        original = original_features[column]
        swapped_column = swapped_features[column]
        if pd.api.types.is_numeric_dtype(original):
            np.testing.assert_allclose(
                original.to_numpy(dtype=float),
                swapped_column.to_numpy(dtype=float),
                equal_nan=True,
            )
        elif not original.astype("string").equals(swapped_column.astype("string")):
            raise AssertionError(f"La feature {column} dépend de l'ordre des joueurs")


def clean_matches(matches: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove unfinished matches, invalid durations and unusable input fields."""

    frame = matches.copy()
    minutes = pd.to_numeric(frame["minutes"], errors="coerce")
    score = frame["score"].astype("string").str.upper()
    has_invalid_status = score.str.contains(INVALID_SCORE_PATTERN, regex=True, na=False)
    valid_score = score.notna() & score.str.strip().ne("") & ~has_invalid_status
    valid_minutes = minutes.notna() & np.isfinite(minutes) & (minutes > 0)

    for column in NUMERIC_PLAYER_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    numeric_inputs = frame[NUMERIC_PLAYER_COLUMNS]
    valid_numeric_inputs = numeric_inputs.notna().all(axis=1) & np.isfinite(
        numeric_inputs.to_numpy(dtype=float)
    ).all(axis=1)
    valid_categories = (
        frame["surface"].notna()
        & frame["tourney_level"].notna()
        & frame["round"].notna()
        & frame["best_of"].isin([3, 5])
        & frame["tourney_date"].notna()
    )

    valid = valid_score & valid_minutes & valid_numeric_inputs & valid_categories
    valid_matches = frame.loc[valid].copy()
    if valid_matches.empty:
        raise ValueError("Aucun match valide après nettoyage")

    _validate_player_order_invariance(valid_matches)
    features = build_features(valid_matches)
    features = features.dropna(subset=["year", *MODEL_FEATURE_COLUMNS, TARGET_COLUMN])
    features["year"] = features["year"].astype(int)
    features[TARGET_COLUMN] = features[TARGET_COLUMN].astype(float)

    summary = {
        "raw_rows": int(len(frame)),
        "rows_with_retirement_or_walkover": int(has_invalid_status.sum()),
        "rows_with_invalid_minutes": int((~valid_minutes).sum()),
        "rows_with_missing_or_invalid_inputs": int((~valid_numeric_inputs | ~valid_categories).sum()),
        "kept_rows": int(len(features)),
        "excluded_rows": int(len(frame) - len(features)),
    }
    return features, summary


def preprocess_dataset(raw_dir: Path, output_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load, clean and save the complete feature table."""

    raw_matches = load_raw_matches(raw_dir)
    features, summary = clean_matches(raw_matches)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)
    return features, summary


def main() -> None:
    """CLI entry point for feature generation."""

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "raw")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=root / "data" / "processed" / "matches_features.csv",
    )
    args = parser.parse_args()
    _, summary = preprocess_dataset(args.raw_dir, args.output_path)
    for name, value in summary.items():
        print(f"{name}: {value:,}")


if __name__ == "__main__":
    main()
