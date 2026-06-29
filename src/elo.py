"""
elo.py
------
Builds a historical Elo-style strength rating for every national team from
~150 years of international match results (1872-present).

Methodology is adapted from the long-standing "World Football Elo Ratings"
system (eloratings.net):
    - Base K-factor scaled by competition importance (friendly vs. World Cup).
    - Goal-difference multiplier so a 4-0 win moves ratings more than a 1-0 win.
    - A home-advantage adjustment (ignored when the match is at a neutral venue).

This is feature engineering from raw match results, not a pre-built rating
feed. The output (elo_history) is later used as the input features for the
match-outcome classifier in features.py / train.py.
"""

import numpy as np
import pandas as pd

START_RATING = 1500.0
HOME_ADVANTAGE = 100.0  # Elo points added to the home team's effective rating

# Importance weight by competition tier (mirrors eloratings.net categories)
TOURNAMENT_WEIGHT = {
    "FIFA World Cup": 60,
    "FIFA World Cup qualification": 40,
    "Confederations Cup": 50,
}
DEFAULT_WEIGHT = 30      # continental championships, Nations League, etc.
FRIENDLY_WEIGHT = 20


def tournament_weight(tournament: str) -> int:
    if tournament in TOURNAMENT_WEIGHT:
        return TOURNAMENT_WEIGHT[tournament]
    if "friendly" in tournament.lower():
        return FRIENDLY_WEIGHT
    if "qualification" in tournament.lower():
        return 35
    return DEFAULT_WEIGHT


def goal_diff_multiplier(goal_diff: int) -> float:
    """Bigger wins move the rating more, with diminishing returns."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    elif gd == 2:
        return 1.5
    else:
        return (11 + gd) / 8.0


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def build_elo_history(results: pd.DataFrame) -> pd.DataFrame:
    """
    Walk through every match in chronological order and update Elo ratings.

    Returns a dataframe with one row per match containing the PRE-MATCH
    Elo rating of each team (i.e. the rating *before* this match's result
    is incorporated) — this avoids leaking the match's own outcome into
    the features used to predict it.
    """
    df = results.sort_values("date").reset_index(drop=True).copy()
    ratings = {}

    pre_elo_home = np.empty(len(df))
    pre_elo_away = np.empty(len(df))

    for i, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        r_home = ratings.get(home, START_RATING)
        r_away = ratings.get(away, START_RATING)

        pre_elo_home[i] = r_home
        pre_elo_away[i] = r_away

        # Skip rating update if scores are missing (future / unplayed fixtures)
        if pd.isna(row["home_score"]) or pd.isna(row["away_score"]):
            continue

        home_adv = 0.0 if row["neutral"] else HOME_ADVANTAGE
        exp_home = expected_score(r_home + home_adv, r_away)

        if row["home_score"] > row["away_score"]:
            actual_home = 1.0
        elif row["home_score"] < row["away_score"]:
            actual_home = 0.0
        else:
            actual_home = 0.5

        gd = int(row["home_score"] - row["away_score"])
        k = tournament_weight(row["tournament"]) * goal_diff_multiplier(gd)

        delta = k * (actual_home - exp_home)
        ratings[home] = r_home + delta
        ratings[away] = r_away - delta

    df["elo_home_pre"] = pre_elo_home
    df["elo_away_pre"] = pre_elo_away
    return df, ratings


if __name__ == "__main__":
    results = pd.read_csv("data/results.csv")
    results["date"] = pd.to_datetime(results["date"])
    hist, final_ratings = build_elo_history(results)
    hist.to_csv("outputs/elo_match_history.csv", index=False)

    top20 = sorted(final_ratings.items(), key=lambda x: -x[1])[:20]
    print("Current Elo top 20 (as of latest match in dataset):")
    for rank, (team, rating) in enumerate(top20, 1):
        print(f"{rank:>2}. {team:<25} {rating:6.1f}")
