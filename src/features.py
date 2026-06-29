"""
features.py
------------
Builds the modeling dataset: one row per FIFA World Cup match, with
pre-match Elo ratings (and the resulting feature set) plus the 3-class
outcome label the model will learn to predict.

Classes:
    H = home team win
    D = draw
    A = away team win
"""

import numpy as np
import pandas as pd
from elo import build_elo_history


def label_result(home_score, away_score):
    if pd.isna(home_score) or pd.isna(away_score):
        return np.nan
    if home_score > away_score:
        return "H"
    elif home_score < away_score:
        return "A"
    return "D"


def build_world_cup_dataset(results_path="data/results.csv"):
    results = pd.read_csv(results_path)
    results["date"] = pd.to_datetime(results["date"])

    # Elo must be built on the FULL history (all competitions), not just
    # World Cup matches, since club/country form carries across competitions.
    hist, final_ratings = build_elo_history(results)

    wc = hist[hist["tournament"] == "FIFA World Cup"].copy()

    wc["elo_diff"] = wc["elo_home_pre"] - wc["elo_away_pre"]
    wc["neutral_int"] = wc["neutral"].astype(int)
    # Effective Elo difference once home advantage is accounted for
    wc["elo_diff_adj"] = wc["elo_diff"] + np.where(wc["neutral_int"] == 1, 0, 100)

    wc["result"] = [label_result(h, a) for h, a in zip(wc["home_score"], wc["away_score"])]
    wc["year"] = wc["date"].dt.year

    feature_cols = ["elo_home_pre", "elo_away_pre", "elo_diff", "elo_diff_adj", "neutral_int"]
    return wc, feature_cols, final_ratings


if __name__ == "__main__":
    wc, feature_cols, ratings = build_world_cup_dataset()
    print(wc[["date", "home_team", "away_team", "home_score", "away_score",
              "elo_home_pre", "elo_away_pre", "result"]].tail(20).to_string())
    print("\nTotal World Cup matches:", len(wc))
    print("Matches with a result (playable so far):", wc["result"].notna().sum())
    print("Unplayed / upcoming fixtures:", wc["result"].isna().sum())
    print("\nClass balance:")
    print(wc["result"].value_counts(normalize=True).round(3))
