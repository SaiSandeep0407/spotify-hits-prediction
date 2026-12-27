"""Step 1: clean the Spotify tracks table, dedupe and build the hit target."""
import json

import pandas as pd

from common import (
    CLEAN, RAW, REPORTS, TARGET, HIT_THRESHOLD,
    NUM_FEATURES, CAT_FEATURES, FEATURES, split_random,
)

INPUT_CSV = RAW / "spotify_tracks.csv"
OUTPUT_PARQUET = CLEAN / "tracks.parquet"
VALIDATION_JSON = REPORTS / "validation.json"


def main():
    df = pd.read_csv(INPUT_CSV)
    print(f"Raw rows: {len(df)}, columns: {df.shape[1]}")

    # Drop the unnamed index column from Kaggle
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")

    # Drop the single row with missing track metadata
    before = len(df)
    df = df.dropna(subset=["track_name", "artists", "album_name"]).reset_index(drop=True)
    print(f"Dropped {before - len(df)} rows with missing names")

    # A track can appear once per genre. Keep one row per track (alphabetically first genre).
    df = df.sort_values(["track_id", "track_genre"]).drop_duplicates("track_id", keep="first")
    df = df.reset_index(drop=True)
    print(f"Unique tracks after dedupe: {len(df)}")

    # Features
    df["duration_min"] = df["duration_ms"] / 60000.0
    df["explicit"] = df["explicit"].astype(int)
    df["is_collab"] = df["artists"].str.contains(";", regex=False).astype(int)

    # Target: popular track (Spotify popularity >= 70)
    df[TARGET] = (df["popularity"] >= HIT_THRESHOLD).astype(int)

    # Checks
    assert len(df) == 89740, f"Expected 89740 unique tracks, got {len(df)}"
    assert df["track_id"].is_unique, "Duplicate track_id after dedupe"
    assert df[FEATURES].isna().sum().sum() == 0, "Missing values in model features"
    assert df[TARGET].isna().sum() == 0, "Missing target"
    assert set(df[TARGET].unique()) <= {0, 1}, "Target is not binary"
    for col in ["danceability", "energy", "speechiness", "acousticness",
                "instrumentalness", "liveness", "valence"]:
        assert df[col].between(0, 1).all(), f"{col} outside 0-1"
    assert df["popularity"].between(0, 100).all(), "popularity outside 0-100"
    assert df["duration_min"].between(0, 120).all(), "duration outside expected range"
    assert df["track_genre"].nunique() >= 100, "Too few genres"

    train, test = split_random(df)
    assert len(train) + len(test) == len(df), "Split lost rows"
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.002, "Split hit rates differ"

    keep_cols = (
        ["track_id", "track_name", "artists", "album_name", "track_genre",
         "popularity", TARGET]
        + NUM_FEATURES
    )
    keep_cols = list(dict.fromkeys(keep_cols))
    df_out = df[keep_cols].copy()

    CLEAN.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"Wrote {OUTPUT_PARQUET} ({len(df_out)} rows x {len(df_out.columns)} cols)")

    validation = {
        "rows": int(len(df_out)),
        "artists": int(df_out["artists"].nunique()),
        "genres": int(df_out["track_genre"].nunique()),
        "target": TARGET,
        "target_rule": f"popularity >= {HIT_THRESHOLD}",
        "hit_rate_overall": round(float(df_out[TARGET].mean()), 4),
        "hits": int(df_out[TARGET].sum()),
        "split": "stratified random 80/20",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_hit_rate": round(float(train[TARGET].mean()), 4),
        "test_hit_rate": round(float(test[TARGET].mean()), 4),
        "n_features": len(FEATURES),
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(VALIDATION_JSON, "w") as f:
        json.dump(validation, f, indent=2)
    print(f"Wrote {VALIDATION_JSON}")
    print(f"Validation: train={validation['train_rows']} (hit {validation['train_hit_rate']:.3f}), "
          f"test={validation['test_rows']} (hit {validation['test_hit_rate']:.3f}), "
          f"features={validation['n_features']}")


if __name__ == "__main__":
    main()
