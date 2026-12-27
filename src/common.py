"""Shared paths, feature lists and helpers for the Spotify hits study."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
CLEAN = DATA / "clean"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
MODELS = ROOT / "models"
for _p in (CLEAN, FIG, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "hit"
HIT_THRESHOLD = 70
TEST_SIZE = 0.2

# 15 numeric features from track audio and metadata
NUM_FEATURES = [
    "duration_min", "explicit", "is_collab",
    "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "time_signature",
]

CAT_FEATURES = ["track_genre"]
FEATURES = NUM_FEATURES + CAT_FEATURES

# Columns that are NOT features (ids, names, target source)
POST_OR_META = ["track_id", "track_name", "album_name", "artists", "popularity"]

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.autolayout": True,
})

PALETTE = {"primary": "#1DB954", "goal": "#191414", "ok": "#3A7D44", "muted": "#8A8F98"}


def load_clean() -> pd.DataFrame:
    """Load the tracks table written by 01_prepare.py."""
    return pd.read_parquet(CLEAN / "tracks.parquet")


def split_random(df: pd.DataFrame):
    """Return (train, test) stratified random split (80/20) by the target."""
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def save_fig(fig, name: str):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}")
