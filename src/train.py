"""
train.py
--------
Trains and evaluates classifiers that predict FIFA World Cup match outcomes
(Home win / Draw / Away win) from pre-match Elo ratings.

Validation strategy (no leakage):
    TRAIN  -> World Cups 1930-2014   (888 matches)
    TEST A -> World Cups 2018 & 2022 (124 matches)  -- standard holdout
    TEST B -> World Cup 2026, matches played so far  -- the most recent
              possible out-of-sample test, using a tournament the model
              never saw during training.

Models compared:
    0. Baseline   - always predict the class-frequency prior (no skill)
    1. Elo-only   - "higher Elo team wins, no draws" rule of thumb
    2. Logistic Regression (multinomial)
    3. Random Forest
    4. Gradient Boosting

Metrics: accuracy, multi-class log loss, and Brier score (the standard way
prediction-market / forecasting quality is judged - lower is better-calibrated).
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from sklearn.calibration import calibration_curve

from features import build_world_cup_dataset

CLASSES = ["H", "D", "A"]


def class_probs_baseline(y_train):
    """Predict the same class-frequency distribution for every match."""
    freqs = y_train.value_counts(normalize=True).reindex(CLASSES).fillna(0).values
    return freqs


def elo_rule_probs(elo_diff_adj, margin=400.0):
    """
    A simple, explainable (non-ML) rule: convert Elo difference into a
    win probability via the standard logistic Elo formula, split a fixed
    slice off the top for draws. This is the 'expert heuristic' baseline
    that the learned models need to beat to justify using ML at all.
    """
    p_home_no_draw = 1.0 / (1.0 + 10 ** (-elo_diff_adj / margin))
    p_draw = 0.24  # historical WC draw rate
    p_home = p_home_no_draw * (1 - p_draw)
    p_away = (1 - p_home_no_draw) * (1 - p_draw)
    return np.column_stack([p_home, np.full_like(p_home, p_draw), p_away])


def evaluate(name, y_true, proba, label_order=CLASSES):
    y_idx = y_true.map({c: i for i, c in enumerate(label_order)}).values
    preds = np.array(label_order)[proba.argmax(axis=1)]
    acc = accuracy_score(y_true, preds)
    ll = log_loss(y_idx, proba, labels=list(range(len(label_order))))
    # multi-class Brier score = mean squared error between one-hot and proba
    onehot = np.eye(len(label_order))[y_idx]
    brier = np.mean(np.sum((proba - onehot) ** 2, axis=1))
    print(f"{name:<24} acc={acc:0.3f}   log_loss={ll:0.3f}   brier={brier:0.3f}")
    return {"model": name, "accuracy": acc, "log_loss": ll, "brier": brier}


def main():
    wc, feature_cols, final_ratings = build_world_cup_dataset()
    played = wc[wc["result"].notna()].copy()

    train = played[played["year"] <= 2014]
    test_a = played[(played["year"] == 2018) | (played["year"] == 2022)]
    test_b = played[played["year"] == 2026]

    print(f"Train matches (1930-2014): {len(train)}")
    print(f"Test A matches (2018+2022): {len(test_a)}")
    print(f"Test B matches (2026 so far): {len(test_b)}")

    X_train, y_train = train[feature_cols], train["result"]
    X_test_a, y_test_a = test_a[feature_cols], test_a["result"]
    X_test_b, y_test_b = test_b[feature_cols], test_b["result"]

    scaler = StandardScaler().fit(X_train)
    Xtr_s = scaler.transform(X_train)
    Xa_s = scaler.transform(X_test_a)
    Xb_s = scaler.transform(X_test_b)

    results_log = []

    # --- 0. Naive baseline ---
    freq = class_probs_baseline(y_train)
    evaluate("Baseline (class freq)", y_test_a, np.tile(freq, (len(y_test_a), 1)))

    # --- 1. Elo heuristic rule (no ML) ---
    elo_proba_a = elo_rule_probs(X_test_a["elo_diff_adj"].values)
    r = evaluate("Elo heuristic rule", y_test_a, elo_proba_a)
    results_log.append(r)

    # --- 2. Logistic Regression ---
    logreg = LogisticRegression(max_iter=2000)
    logreg.fit(Xtr_s, y_train)
    proba_a = logreg.predict_proba(Xa_s)[:, [list(logreg.classes_).index(c) for c in CLASSES]]
    r = evaluate("Logistic Regression", y_test_a, proba_a)
    results_log.append(r)

    # --- 3. Random Forest ---
    rf = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=15, random_state=42)
    rf.fit(X_train, y_train)
    proba_a_rf = rf.predict_proba(X_test_a)[:, [list(rf.classes_).index(c) for c in CLASSES]]
    r = evaluate("Random Forest", y_test_a, proba_a_rf)
    results_log.append(r)

    # --- 4. Gradient Boosting ---
    gb = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=42)
    gb.fit(X_train, y_train)
    proba_a_gb = gb.predict_proba(X_test_a)[:, [list(gb.classes_).index(c) for c in CLASSES]]
    r = evaluate("Gradient Boosting", y_test_a, proba_a_gb)
    results_log.append(r)

    print("\n--- Test B: World Cup 2026 (most recent, never seen in training) ---")
    elo_proba_b = elo_rule_probs(X_test_b["elo_diff_adj"].values)
    evaluate("Elo heuristic rule", y_test_b, elo_proba_b)
    proba_b_lr = logreg.predict_proba(Xb_s)[:, [list(logreg.classes_).index(c) for c in CLASSES]]
    evaluate("Logistic Regression", y_test_b, proba_b_lr)
    proba_b_rf = rf.predict_proba(X_test_b)[:, [list(rf.classes_).index(c) for c in CLASSES]]
    evaluate("Random Forest", y_test_b, proba_b_rf)
    proba_b_gb = gb.predict_proba(X_test_b)[:, [list(gb.classes_).index(c) for c in CLASSES]]
    r = evaluate("Gradient Boosting", y_test_b, proba_b_gb)

    with open("outputs/test_metrics.json", "w") as f:
        json.dump(results_log, f, indent=2)

    # ---------- Calibration plot (Test A, the chosen production model = Logistic Regression) ----------
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    p_home_pred = proba_a[:, 0]
    frac_pos, mean_pred = calibration_curve((y_test_a == "H").astype(int), p_home_pred, n_bins=5, strategy="quantile")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", label="Perfectly calibrated")
    ax.plot(mean_pred, frac_pos, marker="o", color="#1f6f54", label="Model (home win prob.)")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration: predicted vs. actual home-win rate\n(2018 & 2022 World Cups, held out)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/calibration_plot.png", dpi=160)

    # ---------- Feature importance (Gradient Boosting) ----------
    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    importances = gb.feature_importances_
    order = np.argsort(importances)
    ax2.barh(np.array(feature_cols)[order], importances[order], color="#1f6f54")
    ax2.set_title("Feature importance (Gradient Boosting)")
    fig2.tight_layout()
    fig2.savefig("figures/feature_importance.png", dpi=160)

    # ---------- Elo trajectories of a few historically dominant teams ----------
    results_full = pd.read_csv("data/results.csv")
    results_full["date"] = pd.to_datetime(results_full["date"])
    from elo import build_elo_history
    hist_all, _ = build_elo_history(results_full)
    fig3, ax3 = plt.subplots(figsize=(8, 4.5))
    for team, color in [("Brazil", "#ffcc29"), ("Germany", "#444444"),
                        ("Argentina", "#75aadb"), ("France", "#0055A4")]:
        sub = hist_all[(hist_all["home_team"] == team) | (hist_all["away_team"] == team)].copy()
        sub["elo"] = np.where(sub["home_team"] == team, sub["elo_home_pre"], sub["elo_away_pre"])
        sub = sub.sort_values("date")
        ax3.plot(sub["date"], sub["elo"], label=team, color=color, linewidth=1.2)
    ax3.set_title("154 years of Elo history for four World Cup heavyweights")
    ax3.set_ylabel("Elo rating")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig("figures/elo_trajectories.png", dpi=160)

    print("\nSaved figures to figures/ and metrics to outputs/test_metrics.json")

    # Persist the chosen production model's coefficients for the live demo
    coef_summary = {
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "feature_cols": feature_cols,
        "classes": list(logreg.classes_),
        "coef": logreg.coef_.tolist(),
        "intercept": logreg.intercept_.tolist(),
    }
    with open("outputs/logreg_model.json", "w") as f:
        json.dump(coef_summary, f, indent=2)


if __name__ == "__main__":
    main()
