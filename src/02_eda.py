"""Step 2: exploratory analysis and figures for the Spotify hits study."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    REPORTS, NUM_FEATURES, TARGET, HIT_THRESHOLD, PALETTE,
    load_clean, split_random, save_fig,
)

EDA_JSON = REPORTS / "eda_stats.json"


def main():
    df = load_clean()
    print(f"Loaded {len(df)} tracks, {df['track_genre'].nunique()} genres, {df['artists'].nunique()} artists")

    stats = {}
    stats["hit_rate_overall"] = round(float(df[TARGET].mean()), 4)

    # ---------- fig01: target overview ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df["popularity"], bins=range(0, 102, 2), color=PALETTE["primary"], alpha=0.85)
    axes[0].axvline(HIT_THRESHOLD, color=PALETTE["goal"], ls="--", lw=1.5,
                    label=f"Hit threshold = {HIT_THRESHOLD}")
    axes[0].set_xlabel("Spotify popularity (0-100)")
    axes[0].set_ylabel("Tracks")
    axes[0].set_title("Popularity distribution")
    axes[0].legend(fontsize=8)

    counts = df[TARGET].value_counts().sort_index()
    axes[1].bar(["Not a hit", "Hit"], [counts.get(0, 0), counts.get(1, 0)],
                color=[PALETTE["muted"], PALETTE["primary"]])
    for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        axes[1].text(i, v, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("Target balance")
    axes[1].set_ylabel("Tracks")
    axes[1].set_ylim(0, counts.max() * 1.18)
    save_fig(fig, "fig01_target_overview.png")

    # ---------- fig02: hit rate by genre ----------
    g = df.groupby("track_genre").agg(
        tracks=(TARGET, "size"), hits=(TARGET, "sum"), hit_rate=(TARGET, "mean"),
        median_popularity=("popularity", "median"),
    )
    g_show = g[g["tracks"] >= 100].sort_values("hit_rate", ascending=False)
    top = g_show.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.barh(top.index, top["hit_rate"] * 100, color=PALETTE["primary"])
    ax.axvline(df[TARGET].mean() * 100, color="black", ls="--", lw=1,
               label=f"Overall {df[TARGET].mean() * 100:.1f}%")
    for i, (r, n) in enumerate(zip(top["hit_rate"], top["tracks"])):
        ax.text(r * 100 + 0.15, i, f"{r * 100:.1f}% (n={n:,})", va="center", fontsize=7.5)
    ax.set_xlabel("Hit rate (%)")
    ax.set_title("Top 20 genres by hit rate (genres with 100+ tracks)")
    ax.set_xlim(0, top["hit_rate"].max() * 100 * 1.35)
    ax.legend(loc="lower right", fontsize=8)
    save_fig(fig, "fig02_hit_by_genre.png")

    stats["genres_with_zero_hits"] = int((g["hits"] == 0).sum())
    stats["genre_table_head"] = g_show.head(10).round(4).reset_index().to_dict(orient="records")
    stats["genre_table_tail"] = g.sort_values("hit_rate").head(10).round(4).reset_index().to_dict(orient="records")

    # ---------- fig03: audio profiles of hits vs non-hits ----------
    audio = ["danceability", "energy", "valence", "loudness", "acousticness", "instrumentalness"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    profile = {}
    for ax, col in zip(axes.ravel(), audio):
        bins = 40
        ax.hist(df.loc[df[TARGET] == 0, col], bins=bins, density=True, alpha=0.55,
                color=PALETTE["muted"], label="Not a hit")
        ax.hist(df.loc[df[TARGET] == 1, col], bins=bins, density=True, alpha=0.55,
                color=PALETTE["primary"], label="Hit")
        ax.set_title(col, fontsize=10)
        ax.set_yticks([])
        profile[col] = {
            "hit_mean": round(float(df.loc[df[TARGET] == 1, col].mean()), 3),
            "nonhit_mean": round(float(df.loc[df[TARGET] == 0, col].mean()), 3),
        }
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Audio features: hits vs other tracks", fontweight="bold", y=1.02)
    save_fig(fig, "fig03_audio_profiles.png")
    stats["audio_profile"] = profile

    # ---------- fig04: correlations with hit ----------
    corr = df[NUM_FEATURES + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET)
    corr = corr.sort_values(key=np.abs, ascending=False)
    top_corr = corr.head(15).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = [PALETTE["primary"] if v > 0 else PALETTE["goal"] for v in top_corr.values]
    ax.barh([c.replace("_", " ") for c in top_corr.index], top_corr.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Correlation with hit (point-biserial)")
    ax.set_title("Top 15 numeric features by correlation with hit")
    ax.tick_params(axis="y", labelsize=8)
    save_fig(fig, "fig04_top_correlations.png")
    stats["top_correlations"] = [
        {"feature": c, "corr": round(float(v), 4)} for c, v in corr.head(15).items()
    ]
    stats["zero_variance_features"] = [c for c in NUM_FEATURES if df[c].nunique() <= 1]

    # ---------- fig05: explicit, collab and duration ----------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ex = df.groupby("explicit")[TARGET].agg(["mean", "size"])
    axes[0].bar(["Not explicit", "Explicit"], [ex.loc[0, "mean"] * 100, ex.loc[1, "mean"] * 100],
                color=[PALETTE["muted"], PALETTE["primary"]])
    for i, r in enumerate(ex.index):
        axes[0].text(i, ex.loc[r, "mean"] * 100 + 0.15,
                     f"{ex.loc[r, 'mean'] * 100:.1f}%\nn={ex.loc[r, 'size']:,}",
                     ha="center", fontsize=8)
    axes[0].axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
    axes[0].set_title("Hit rate: explicit flag")
    axes[0].set_ylabel("Hit rate (%)")
    axes[0].set_ylim(0, ex["mean"].max() * 100 * 1.35)

    co = df.groupby("is_collab")[TARGET].agg(["mean", "size"])
    axes[1].bar(["Solo artist", "Collab"], [co.loc[0, "mean"] * 100, co.loc[1, "mean"] * 100],
                color=[PALETTE["muted"], PALETTE["primary"]])
    for i, r in enumerate(co.index):
        axes[1].text(i, co.loc[r, "mean"] * 100 + 0.15,
                     f"{co.loc[r, 'mean'] * 100:.1f}%\nn={co.loc[r, 'size']:,}",
                     ha="center", fontsize=8)
    axes[1].axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
    axes[1].set_title("Hit rate: solo vs collab")
    axes[1].set_ylim(0, co["mean"].max() * 100 * 1.35)

    df["_dur_bin"] = pd.cut(df["duration_min"], [0, 2, 3, 4, 5, 120],
                            labels=["<=2m", "2-3m", "3-4m", "4-5m", ">5m"])
    db = df.groupby("_dur_bin", observed=True)[TARGET].agg(["mean", "size"])
    axes[2].bar(db.index.astype(str), db["mean"] * 100, color=PALETTE["primary"])
    for i, (r, n) in enumerate(zip(db["mean"], db["size"])):
        axes[2].text(i, r * 100 + 0.15, f"{r * 100:.1f}%", ha="center", fontsize=8)
    axes[2].axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
    axes[2].set_title("Hit rate: track length")
    axes[2].tick_params(axis="x", labelsize=8)
    axes[2].set_ylim(0, db["mean"].max() * 100 * 1.3)
    save_fig(fig, "fig05_explicit_collab_duration.png")
    stats["explicit"] = {str(k): {"hit_rate": round(float(v["mean"]), 4),
                                  "tracks": int(v["size"])} for k, v in ex.iterrows()}
    stats["collab"] = {str(k): {"hit_rate": round(float(v["mean"]), 4),
                                "tracks": int(v["size"])} for k, v in co.iterrows()}
    stats["duration_bins"] = {str(k): {"hit_rate": round(float(v["mean"]), 4),
                                       "tracks": int(v["size"])} for k, v in db.iterrows()}

    # ---------- fig06: danceability vs energy ----------
    sample = df.sample(min(20000, len(df)), random_state=42)
    hit = sample[TARGET] == 1
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    ax.scatter(sample.loc[~hit, "danceability"], sample.loc[~hit, "energy"],
               s=4, alpha=0.15, color=PALETTE["muted"], label="Not a hit")
    ax.scatter(sample.loc[hit, "danceability"], sample.loc[hit, "energy"],
               s=7, alpha=0.45, color=PALETTE["primary"], label="Hit")
    ax.set_xlabel("Danceability")
    ax.set_ylabel("Energy")
    ax.set_title("Danceability vs energy (20k sample)")
    ax.legend(fontsize=8, loc="upper left")
    save_fig(fig, "fig06_danceability_energy.png")

    # ---------- fig07: top artists by hit count ----------
    ar = df.groupby("artists").agg(
        tracks=(TARGET, "size"), hits=(TARGET, "sum"), hit_rate=(TARGET, "mean"),
        median_popularity=("popularity", "median"),
    )
    ar_show = ar[ar["hits"] >= 5].sort_values("hits", ascending=False)
    top_ar = ar_show.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(top_ar.index, top_ar["hits"], color=PALETTE["primary"])
    for i, (h, n) in enumerate(zip(top_ar["hits"], top_ar["tracks"])):
        ax.text(h + 0.2, i, f"{int(h)} of {int(n)}", va="center", fontsize=8)
    ax.set_xlabel("Tracks with popularity >= 70")
    ax.set_title("Artists with the most hit tracks")
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlim(0, top_ar["hits"].max() * 1.25)
    save_fig(fig, "fig07_top_artists.png")
    stats["artists_with_5plus_hits"] = int(len(ar_show))
    stats["top_artists"] = ar_show.head(10).round(4).reset_index().to_dict(orient="records")

    # ---------- fig08: popularity by common genre ----------
    common = df["track_genre"].value_counts().head(12).index.tolist()
    data = [df.loc[df["track_genre"] == gname, "popularity"].values for gname in common]
    order = np.argsort([np.median(x) for x in data])
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.boxplot([data[i] for i in order], vert=False,
               tick_labels=[common[i] for i in order], showfliers=False)
    ax.axvline(HIT_THRESHOLD, color=PALETTE["goal"], ls="--", lw=1.2, label="Hit threshold")
    ax.set_xlabel("Spotify popularity")
    ax.set_title("Popularity by the 12 most common genres")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8)
    save_fig(fig, "fig08_popularity_by_genre.png")
    stats["common_genres"] = common

    train, test = split_random(df)
    stats["rows_train"] = int(len(train))
    stats["rows_test"] = int(len(test))

    with open(EDA_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote {EDA_JSON}")
    print("EDA complete.")


if __name__ == "__main__":
    main()
