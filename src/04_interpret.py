"""Step 4: permutation importance, SHAP, PDP, genres, artists and final figures."""
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from common import (
    REPORTS, MODELS, FEATURES, NUM_FEATURES, TARGET, RANDOM_STATE,
    PALETTE, load_clean, split_random, save_fig,
)

MODEL_PATH = MODELS / "hit_model.joblib"
PERM_CSV = REPORTS / "permutation_importance.csv"
SHAP_CSV = REPORTS / "shap_mean_abs.csv"
INTERP_JSON = REPORTS / "interpretation.json"
GENRE_CSV = REPORTS / "genre_performance.csv"
ARTIST_CSV = REPORTS / "artist_performance.csv"
HITS_CSV = REPORTS / "biggest_hits.csv"
MISS_CSV = REPORTS / "biggest_misses.csv"
LIFT_CSV = REPORTS / "lift_deciles.csv"


def pretty(name: str) -> str:
    return name.replace("_", " ")


def main():
    t0 = time.time()
    df = load_clean()
    train, test = split_random(df)
    model = joblib.load(MODEL_PATH)
    print(f"Loaded model, test rows {len(test)}")

    X_test = test[FEATURES].reset_index(drop=True)
    y_test = test[TARGET].reset_index(drop=True)
    p_test = model.predict_proba(X_test)[:, 1]

    # ---------- permutation importance ----------
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test), size=min(5000, len(X_test)), replace=False)
    print("Permutation importance on 5000 test rows...")
    t1 = time.time()
    perm = permutation_importance(
        model, X_test.iloc[idx], y_test.iloc[idx],
        scoring="neg_log_loss", n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1,
    )
    perm_tbl = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    perm_tbl.to_csv(PERM_CSV, index=False)
    print(f"Wrote {PERM_CSV} ({time.time() - t1:.0f}s)")
    print(perm_tbl.head(12).to_string(index=False))

    top20 = perm_tbl.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh([pretty(f) for f in top20["feature"]], top20["importance_mean"],
            xerr=top20["importance_std"], color=PALETTE["primary"], alpha=0.85)
    ax.set_xlabel("Mean drop in log loss when feature is shuffled")
    ax.set_title("Permutation importance, top 20 features")
    ax.tick_params(axis="y", labelsize=8)
    save_fig(fig, "fig15_permutation_importance.png")

    # ---------- SHAP ----------
    print("SHAP values on 500 test rows...")
    t1 = time.time()
    s_idx = rng.choice(len(X_test), size=min(500, len(X_test)), replace=False)
    X_s = X_test.iloc[s_idx].reset_index(drop=True)
    pre = model.named_steps["pre"]
    est = model.named_steps["model"]
    Xt = np.asarray(pre.transform(X_s))
    names = list(pre.get_feature_names_out())
    explainer = shap.TreeExplainer(est)
    sv = explainer.shap_values(Xt, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    print(f"SHAP shape {sv.shape} ({time.time() - t1:.0f}s)")

    base_names = []
    for n in names:
        b = n.split("__", 1)[1]
        if b.startswith("track_genre_"):
            b = "track_genre"
        base_names.append(b)
    shap_df = pd.DataFrame({"feature": base_names, "mean_abs": np.abs(sv).mean(axis=0)})
    shap_tbl = shap_df.groupby("feature", as_index=False)["mean_abs"].sum() \
        .sort_values("mean_abs", ascending=False).reset_index(drop=True)
    shap_tbl["mean_abs"] = shap_tbl["mean_abs"].round(5)
    shap_tbl.to_csv(SHAP_CSV, index=False)
    print(f"Wrote {SHAP_CSV}")
    print(shap_tbl.head(12).to_string(index=False))

    top20s = shap_tbl.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh([pretty(f) for f in top20s["feature"]], top20s["mean_abs"],
            color=PALETTE["goal"], alpha=0.85)
    ax.set_xlabel("Mean |SHAP value| (log-odds scale)")
    ax.set_title("SHAP importance, top 20 features")
    ax.tick_params(axis="y", labelsize=8)
    save_fig(fig, "fig16_shap_bar.png")

    # Beeswarm for top 15 individual numeric columns
    num_pos = [i for i, n in enumerate(names) if n.startswith("num__")]
    col_imp = pd.Series(np.abs(sv[:, num_pos]).mean(axis=0), index=[names[i] for i in num_pos])
    top_cols = col_imp.sort_values(ascending=False).head(15).index.tolist()
    top_idx = [names.index(c) for c in top_cols]
    sv_top = sv[:, top_idx]
    Xt_top = Xt[:, top_idx]
    fig = plt.figure(figsize=(8.5, 6.2))
    shap.summary_plot(sv_top, Xt_top, feature_names=[pretty(c.split("__", 1)[1]) for c in top_cols],
                      show=False, max_display=15)
    plt.title("SHAP beeswarm, top 15 numeric features", fontweight="bold")
    plt.tight_layout()
    save_fig(plt.gcf(), "fig17_shap_beeswarm.png")

    # ---------- PDP for top 3 numeric features ----------
    top_num = [f for f in perm_tbl["feature"] if f in NUM_FEATURES][:3]
    print(f"PDP features: {top_num}")
    pdp_rows = []
    X_pdp = X_test.iloc[rng.choice(len(X_test), size=min(3000, len(X_test)), replace=False)].copy()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, feat in zip(axes, top_num):
        grid = np.unique(np.quantile(X_pdp[feat], np.linspace(0.02, 0.98, 20)))
        means = []
        for v in grid:
            X_tmp = X_pdp.copy()
            X_tmp[feat] = v
            means.append(float(model.predict_proba(X_tmp)[:, 1].mean()))
        ax.plot(grid, np.array(means) * 100, marker="o", ms=3, color=PALETTE["primary"])
        ax.axhline(y_test.mean() * 100, ls="--", color=PALETTE["muted"], lw=1)
        ax.set_xlabel(pretty(feat))
        ax.set_ylabel("Mean predicted hit rate (%)")
        ax.set_title(pretty(feat))
        pdp_rows.append({
            "feature": feat,
            "x_min": float(grid[0]), "x_max": float(grid[-1]),
            "p_min": round(min(means), 4), "p_max": round(max(means), 4),
        })
    fig.suptitle("Partial dependence for the top 3 numeric features", fontweight="bold", y=1.03)
    save_fig(fig, "fig18_partial_dependence.png")

    # ---------- lift by predicted decile ----------
    test_out = test.copy()
    test_out["pred"] = p_test
    test_out["decile"] = pd.qcut(test_out["pred"], 10, labels=False, duplicates="drop") + 1
    lift = test_out.groupby("decile").agg(
        tracks=("pred", "size"), mean_pred=("pred", "mean"), actual=("hit", "mean"),
    ).reset_index()
    lift["lift"] = (lift["actual"] / lift["actual"].mean()).round(3)
    lift["mean_pred"] = lift["mean_pred"].round(4)
    lift["actual"] = lift["actual"].round(4)
    lift.to_csv(LIFT_CSV, index=False)
    print(f"Wrote {LIFT_CSV}")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot([0.5, 10.5], [y_test.mean() * 100] * 2, ls="--", color=PALETTE["muted"],
            label=f"Overall {y_test.mean() * 100:.1f}%")
    ax.plot(lift["decile"], lift["actual"] * 100, marker="o", color=PALETTE["primary"],
            label="Actual hit rate")
    ax.plot(lift["decile"], lift["mean_pred"] * 100, marker="s", ls=":", color=PALETTE["goal"],
            label="Mean predicted")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Predicted-probability decile (1 = lowest)")
    ax.set_ylabel("Hit rate (%)")
    ax.set_title("Hit rate by predicted decile on the test set")
    ax.legend(fontsize=8)
    save_fig(fig, "fig19_lift_deciles.png")

    # ---------- genre performance ----------
    genre_tbl = test_out.groupby("track_genre").agg(
        n=("hit", "size"), actual_hits=("hit", "sum"), actual_rate=("hit", "mean"),
        mean_pred=("pred", "mean"),
    ).reset_index()
    genre_tbl["lift"] = (genre_tbl["actual_rate"] / genre_tbl["mean_pred"]).round(3)
    genre_tbl["actual_rate"] = genre_tbl["actual_rate"].round(4)
    genre_tbl["mean_pred"] = genre_tbl["mean_pred"].round(4)
    genre_tbl = genre_tbl.sort_values("actual_rate", ascending=False)
    genre_tbl.to_csv(GENRE_CSV, index=False)
    print(f"Wrote {GENRE_CSV}")

    g_top = genre_tbl[genre_tbl["n"] >= 30].head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    yy = np.arange(len(g_top))
    ax.barh(yy - 0.2, g_top["actual_rate"] * 100, height=0.4, label="Actual", color=PALETTE["primary"])
    ax.barh(yy + 0.2, g_top["mean_pred"] * 100, height=0.4, label="Predicted", color=PALETTE["goal"])
    ax.set_yticks(yy)
    ax.set_yticklabels(g_top["track_genre"], fontsize=8)
    ax.set_xlabel("Hit rate (%)")
    ax.set_title("Top 15 genres: actual vs model hit rate (test set)")
    ax.legend(fontsize=8)
    save_fig(fig, "fig20_genre_performance.png")

    # ---------- artist performance ----------
    ar = test_out.groupby("artists").agg(
        n=("hit", "size"), actual_hits=("hit", "sum"), actual_rate=("hit", "mean"),
        expected_hits=("pred", "sum"),
    ).reset_index()
    ar["diff"] = (ar["actual_hits"] - ar["expected_hits"]).round(2)
    ar["actual_rate"] = ar["actual_rate"].round(4)
    ar["expected_hits"] = ar["expected_hits"].round(2)
    ar_rank = ar[ar["n"] >= 5].sort_values("diff", ascending=False).reset_index(drop=True)
    ar_rank.to_csv(ARTIST_CSV, index=False)
    print(f"Wrote {ARTIST_CSV} ({len(ar_rank)} artists with >=5 test tracks)")

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    aa = ar[ar["n"] >= 3]
    ax.scatter(aa["expected_hits"], aa["actual_hits"], s=18, alpha=0.5, color=PALETTE["primary"])
    lim = [0, max(aa["actual_hits"].max(), aa["expected_hits"].max()) * 1.05]
    ax.plot(lim, lim, ls="--", color="black", lw=1, label="Actual = expected")
    for _, r in ar_rank.head(5).iterrows():
        ax.annotate(str(r["artists"])[:22], (r["expected_hits"], r["actual_hits"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Expected hits (sum of predicted probabilities)")
    ax.set_ylabel("Actual hits")
    ax.set_title("Artists: expected vs actual hits (test set)")
    ax.legend(fontsize=8)
    save_fig(fig, "fig21_artist_performance.png")

    # ---------- biggest hits and misses ----------
    cols = ["track_name", "artists", "track_genre", "popularity", "pred"]

    def fmt(frame):
        f = frame.copy()
        f["pred"] = f["pred"].round(4)
        f["track_name"] = f["track_name"].astype(str).str.slice(0, 60)
        f["artists"] = f["artists"].astype(str).str.slice(0, 40)
        return f[cols].reset_index(drop=True)

    hits = test_out[test_out["hit"] == 1].sort_values("pred", ascending=False).head(15)
    fmt(hits).to_csv(HITS_CSV, index=False)
    misses = test_out[test_out["hit"] == 0].sort_values("pred", ascending=False).head(15)
    fmt(misses).to_csv(MISS_CSV, index=False)
    print(f"Wrote {HITS_CSV} and {MISS_CSV}")

    profile = {}
    for col in ["danceability", "energy", "valence", "loudness", "acousticness",
                "instrumentalness", "liveness", "speechiness", "tempo", "duration_min"]:
        profile[col] = {
            "hit_mean": round(float(test_out.loc[test_out["hit"] == 1, col].mean()), 3),
            "nonhit_mean": round(float(test_out.loc[test_out["hit"] == 0, col].mean()), 3),
        }

    interp = {
        "selected_permutation_top10": perm_tbl.head(10)[
            ["feature", "importance_mean"]].round(5).to_dict(orient="records"),
        "shap_top10": shap_tbl.head(10).to_dict(orient="records"),
        "pdp": pdp_rows,
        "lift_deciles": lift.to_dict(orient="records"),
        "genre_top": genre_tbl.head(5).to_dict(orient="records"),
        "genre_bottom": genre_tbl.tail(5).to_dict(orient="records"),
        "artists_ranked": int(len(ar_rank)),
        "artist_top5_overperformers": ar_rank.head(5)[
            ["artists", "n", "actual_hits", "expected_hits", "diff"]].to_dict(orient="records"),
        "artist_top5_underperformers": ar_rank.tail(5)[
            ["artists", "n", "actual_hits", "expected_hits", "diff"]].to_dict(orient="records"),
        "top_hit_tracks": fmt(hits).head(5).to_dict(orient="records"),
        "top_miss_tracks": fmt(misses).head(5).to_dict(orient="records"),
        "audio_profile_test": profile,
    }
    with open(INTERP_JSON, "w") as f:
        json.dump(interp, f, indent=2)
    print(f"Wrote {INTERP_JSON}")
    print(f"Step 4 finished in {(time.time() - t0):.0f}s")


if __name__ == "__main__":
    main()
