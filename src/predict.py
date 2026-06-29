"""
predict.py
----------
Retrains the production model on EVERY completed match (1930 through the
matches already played in the current, still-running 2026 World Cup) and
uses it to forecast the matches that have not been played yet.

This is genuine forward inference on a live tournament, not a backtest --
as of the run date, the 2026 Round of 32 is still in progress.
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from features import build_world_cup_dataset

CLASSES = ["H", "D", "A"]


def main():
    wc, feature_cols, final_ratings = build_world_cup_dataset()
    played = wc[wc["result"].notna()].copy()
    upcoming = wc[wc["result"].isna()].copy()

    X_train, y_train = played[feature_cols], played["result"]
    scaler = StandardScaler().fit(X_train)
    Xtr_s = scaler.transform(X_train)

    model = LogisticRegression(max_iter=2000)
    model.fit(Xtr_s, y_train)

    X_up_s = scaler.transform(upcoming[feature_cols])
    proba = model.predict_proba(X_up_s)
    cls_order = list(model.classes_)
    col_idx = {c: cls_order.index(c) for c in CLASSES}

    rows = []
    for (_, row), p in zip(upcoming.iterrows(), proba):
        rows.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "elo_home": round(row["elo_home_pre"], 1),
            "elo_away": round(row["elo_away_pre"], 1),
            "p_home_win": round(float(p[col_idx["H"]]), 3),
            "p_draw": round(float(p[col_idx["D"]]), 3),
            "p_away_win": round(float(p[col_idx["A"]]), 3),
        })

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv("outputs/round_of_32_predictions.csv", index=False)
    print(pred_df.to_string(index=False))

    # Export full coefficient set (trained on ALL data) for the in-browser demo
    coef_summary = {
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "feature_cols": feature_cols,
        "classes": cls_order,
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "team_elo": {team: round(rating, 1) for team, rating in final_ratings.items()},
    }
    with open("outputs/production_model.json", "w") as f:
        json.dump(coef_summary, f, indent=2)
    print(f"\nExported {len(final_ratings)} team Elo ratings + model coefficients to outputs/production_model.json")


if __name__ == "__main__":
    main()
