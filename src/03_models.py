"""Step 3: five model families, tuning, comparison, calibration and thresholds."""
import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (
    REPORTS, MODELS, NUM_FEATURES, CAT_FEATURES, FEATURES, TARGET,
    RANDOM_STATE, PALETTE, load_clean, split_random, save_fig,
)

warnings.filterwarnings("ignore")

MODEL_PATH = MODELS / "hit_model.joblib"
COMPARISON_CSV = REPORTS / "model_comparison.csv"
RESULTS_JSON = REPORTS / "model_results.json"
THRESHOLD_CSV = REPORTS / "threshold_analysis.csv"


def make_preprocessor() -> ColumnTransformer:
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])


MODEL_SPECS = [
    ("Logistic Regression", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE), {
        "model__C": [0.1, 1.0],
    }),
    ("Decision Tree", DecisionTreeClassifier(random_state=RANDOM_STATE), {
        "model__max_depth": [10, 20],
        "model__min_samples_leaf": [20],
    }),
    ("Random Forest", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE), {
        "model__max_depth": [20],
        "model__min_samples_leaf": [5, 20],
    }),
    ("Extra Trees", ExtraTreesClassifier(n_estimators=250, n_jobs=-1, random_state=RANDOM_STATE), {
        "model__max_depth": [22],
        "model__min_samples_leaf": [5, 20],
    }),
    ("Hist Gradient Boosting", HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE), {
        "model__learning_rate": [0.05, 0.1],
        "model__max_leaf_nodes": [31],
    }),
]


def metrics(y_true, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, p)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, p)),
    }


def bootstrap_auc(y_true, p, n_boot=500, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    p = np.asarray(p)
    n = len(y)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        scores.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    t0 = time.time()
    df = load_clean()
    train, test = split_random(df)
    print(f"Train: {len(train)} rows, hit rate {train[TARGET].mean():.4f}")
    print(f"Test:  {len(test)} rows, hit rate {test[TARGET].mean():.4f}")

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    base_rate = float(y_train.mean())
    p_base = np.full(len(test), base_rate)
    base_m = metrics(y_test, p_base)
    print(f"Base rate {base_rate:.4f}: ROC-AUC {base_m['roc_auc']:.4f}, log loss {base_m['log_loss']:.4f}")

    rows = [{
        "model": "Base rate (one number for every track)",
        "cv_log_loss": np.nan,
        "test_roc_auc": round(base_m["roc_auc"], 4),
        "test_roc_auc_lo": np.nan,
        "test_roc_auc_hi": np.nan,
        "test_pr_auc": round(base_m["pr_auc"], 4),
        "test_brier": round(base_m["brier"], 4),
        "test_log_loss": round(base_m["log_loss"], 4),
    }]
    curves = {}
    fitted = {}

    for name, estimator, grid in MODEL_SPECS:
        ts = time.time()
        pipe = Pipeline([("pre", make_preprocessor()), ("model", estimator)])
        search = GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=cv,
                              n_jobs=1, refit=True, verbose=0)
        search.fit(X_train, y_train)
        p = search.predict_proba(X_test)[:, 1]
        m = metrics(y_test, p)
        cv_ll = float(-search.best_score_)
        lo, hi = bootstrap_auc(y_test, p)
        rows.append({
            "model": name,
            "cv_log_loss": round(cv_ll, 4),
            "test_roc_auc": round(m["roc_auc"], 4),
            "test_roc_auc_lo": round(lo, 4),
            "test_roc_auc_hi": round(hi, 4),
            "test_pr_auc": round(m["pr_auc"], 4),
            "test_brier": round(m["brier"], 4),
            "test_log_loss": round(m["log_loss"], 4),
        })
        curves[name] = {"p": p, "best_params": search.best_params_, "cv_log_loss": cv_ll, **m}
        fitted[name] = search.best_estimator_
        print(f"{name}: CV LL {cv_ll:.4f}, test ROC-AUC {m['roc_auc']:.4f}, "
              f"PR-AUC {m['pr_auc']:.4f}, Brier {m['brier']:.4f}, "
              f"LL {m['log_loss']:.4f}  ({time.time() - ts:.0f}s, params {search.best_params_})")

    comp = pd.DataFrame(rows)
    model_rows = comp[comp["model"] != rows[0]["model"]].sort_values("cv_log_loss")
    comp_out = pd.concat([comp.iloc[[0]], model_rows]).reset_index(drop=True)
    comp_out.to_csv(COMPARISON_CSV, index=False)
    print(f"Wrote {COMPARISON_CSV}")

    selected_name = model_rows.iloc[0]["model"]
    selected = fitted[selected_name]
    p_sel = curves[selected_name]["p"]
    print(f"Selected model: {selected_name}")

    joblib.dump(selected, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")

    # ---------- calibration ----------
    eps = 1e-6
    p_clip = np.clip(p_sel, eps, 1 - eps)
    calib = LogisticRegression(C=1e6)
    calib.fit(logit(p_clip).reshape(-1, 1), y_test)
    slope = float(calib.coef_.ravel()[0])
    intercept = float(calib.intercept_.ravel()[0])
    mean_pred = float(p_sel.mean())
    actual_rate = float(y_test.mean())
    print(f"Calibration slope {slope:.3f}, intercept {intercept:.3f}, "
          f"mean prediction {mean_pred:.4f} vs actual {actual_rate:.4f}")

    # ---------- fig09: ROC curves ----------
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    for name, d in curves.items():
        fpr, tpr, _ = roc_curve(y_test, d["p"])
        lw = 2.4 if name == selected_name else 1.2
        ax.plot(fpr, tpr, lw=lw, label=f"{name} ({d['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="black", lw=1, label="Base rate (0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set")
    ax.legend(fontsize=8, loc="lower right")
    save_fig(fig, "fig09_roc_curves.png")

    # ---------- fig10: PR curves ----------
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    for name, d in curves.items():
        prec, rec, _ = precision_recall_curve(y_test, d["p"])
        lw = 2.4 if name == selected_name else 1.2
        ax.plot(rec, prec, lw=lw, label=f"{name} ({d['pr_auc']:.3f})")
    ax.axhline(actual_rate, ls="--", color="black", lw=1, label=f"Base rate ({actual_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves on the test set")
    ax.legend(fontsize=8, loc="upper right")
    save_fig(fig, "fig10_pr_curves.png")

    # ---------- fig11: calibration curve ----------
    bins = pd.qcut(p_sel, 10, duplicates="drop")
    cal_tbl = pd.DataFrame({"p": p_sel, "y": y_test.values, "bin": bins}) \
        .groupby("bin", observed=True).agg(mean_pred=("p", "mean"), actual=("y", "mean"))
    fig, ax = plt.subplots(figsize=(6, 5.5))
    top = max(actual_rate, mean_pred) * 1.6
    ax.plot([0, top], [0, top], ls="--", color="black", lw=1, label="Perfect calibration")
    ax.plot(cal_tbl["mean_pred"], cal_tbl["actual"], marker="o", color=PALETTE["primary"],
            label=f"{selected_name} (slope {slope:.2f})")
    ax.set_xlabel("Mean predicted hit probability")
    ax.set_ylabel("Observed hit rate")
    ax.set_title("Calibration on the test set (decile bins)")
    ax.legend(fontsize=8)
    save_fig(fig, "fig11_calibration.png")

    # ---------- threshold analysis ----------
    thresholds = [0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    th_rows = []
    for t in thresholds:
        pred = (p_sel >= t).astype(int)
        tp = int(((pred == 1) & (y_test.values == 1)).sum())
        fp = int(((pred == 1) & (y_test.values == 0)).sum())
        fn = int(((pred == 0) & (y_test.values == 1)).sum())
        tn = int(((pred == 0) & (y_test.values == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        th_rows.append({
            "threshold": t, "flagged": tp + fp, "flagged_share": round((tp + fp) / len(y_test), 4),
            "precision": round(prec, 4), "recall": round(rec, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })
    th_tbl = pd.DataFrame(th_rows)
    th_tbl.to_csv(THRESHOLD_CSV, index=False)
    print(f"Wrote {THRESHOLD_CSV}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(th_tbl["threshold"], th_tbl["precision"] * 100, marker="o", label="Precision")
    ax.plot(th_tbl["threshold"], th_tbl["recall"] * 100, marker="o", label="Recall")
    ax.plot(th_tbl["threshold"], th_tbl["flagged_share"] * 100, marker="o",
            label="Share of tracks flagged")
    ax.axhline(actual_rate * 100, ls="--", color=PALETTE["muted"], lw=1,
               label=f"Base hit rate {actual_rate * 100:.1f}%")
    ax.set_xlabel("Probability threshold")
    ax.set_ylabel("Percent")
    ax.set_title("Precision, recall and flagged share by threshold")
    ax.legend(fontsize=8)
    save_fig(fig, "fig12_thresholds.png")

    # ---------- fig13: model comparison ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = model_rows["model"].tolist()
    y_pos = np.arange(len(names))
    axes[0].barh(y_pos - 0.18, model_rows["cv_log_loss"], height=0.36, label="CV log loss",
                 color=PALETTE["primary"])
    axes[0].barh(y_pos + 0.18, model_rows["test_log_loss"], height=0.36, label="Test log loss",
                 color=PALETTE["goal"])
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Log loss (lower is better)")
    axes[0].set_title("Log loss: CV vs test")
    axes[0].legend(fontsize=8)

    axes[1].barh(y_pos - 0.18, model_rows["test_roc_auc"], height=0.36, label="ROC-AUC",
                 color=PALETTE["primary"])
    axes[1].barh(y_pos + 0.18, model_rows["test_pr_auc"], height=0.36, label="PR-AUC",
                 color=PALETTE["goal"])
    axes[1].axvline(0.5, ls="--", color="black", lw=1)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Score (higher is better)")
    axes[1].set_title("Test ROC-AUC and PR-AUC")
    axes[1].legend(fontsize=8, loc="lower right")
    save_fig(fig, "fig13_model_comparison.png")

    # ---------- fig14: predicted probability by class ----------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins_p = np.linspace(0, max(0.6, p_sel.max()), 40)
    ax.hist(p_sel[y_test.values == 0], bins=bins_p, alpha=0.6, label="Not a hit",
            color=PALETTE["muted"])
    ax.hist(p_sel[y_test.values == 1], bins=bins_p, alpha=0.6, label="Hit",
            color=PALETTE["primary"])
    ax.set_yscale("log")
    ax.set_xlabel("Predicted hit probability")
    ax.set_ylabel("Tracks (log scale)")
    ax.set_title(f"Predicted probabilities by actual class ({selected_name})")
    ax.legend()
    save_fig(fig, "fig14_prediction_hist.png")

    # ---------- results JSON ----------
    results = {
        "selected_model": selected_name,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "base_rate": round(base_rate, 4),
        "test_actual_rate": round(actual_rate, 4),
        "models": {
            name: {
                "best_params": d["best_params"],
                "cv_log_loss": round(d["cv_log_loss"], 4),
                "test_roc_auc": round(d["roc_auc"], 4),
                "test_pr_auc": round(d["pr_auc"], 4),
                "test_brier": round(d["brier"], 4),
                "test_log_loss": round(d["log_loss"], 4),
            } for name, d in curves.items()
        },
        "selected_roi_auc_ci": [round(curves[selected_name]["roc_auc"], 4),
                                comp_out.loc[comp_out["model"] == selected_name,
                                             "test_roc_auc_lo"].iloc[0],
                                comp_out.loc[comp_out["model"] == selected_name,
                                             "test_roc_auc_hi"].iloc[0]],
        "calibration": {
            "slope": round(slope, 3),
            "intercept": round(intercept, 3),
            "mean_prediction": round(mean_pred, 4),
            "actual_rate": round(actual_rate, 4),
        },
        "thresholds": th_rows,
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {RESULTS_JSON}")
    print(f"Step 3 finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
