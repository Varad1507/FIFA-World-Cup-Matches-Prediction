import pandas as pd
import numpy as np

WINDOW = 5

def get_team_history(df, team, current_date):

    history = df[
        (
            (df["home_team"] == team)
            |
            (df["away_team"] == team)
        )
        &
        (df["date"] < current_date)
    ]

    return history.tail(WINDOW)


def get_goals(team, row):

    if row["home_team"] == team:

        goals_for = row["home_score"]
        goals_against = row["away_score"]

    else:

        goals_for = row["away_score"]
        goals_against = row["home_score"]

    return goals_for, goals_against


def calculate_form(team, history):

    points = 0

    for _, row in history.iterrows():

        goals_for, goals_against = get_goals(
            team,
            row
        )

        if goals_for > goals_against:

            points += 3

        elif goals_for == goals_against:

            points += 1

    return points


def attack_strength(team, history):

    goals = []

    for _, row in history.iterrows():

        goals_for, _ = get_goals(
            team,
            row
        )

        goals.append(goals_for)

    if len(goals) == 0:

        return 0

    return np.mean(goals)


def defense_strength(team, history):

    conceded = []

    for _, row in history.iterrows():

        _, goals_against = get_goals(
            team,
            row
        )

        conceded.append(goals_against)

    if len(conceded) == 0:

        return 0

    return np.mean(conceded)


def build_team_strength_dataset():

    df = pd.read_csv(
        "results_with_elo.csv"
    )

    df["date"] = pd.to_datetime(
        df["date"]
    )

    team_a_form = []
    team_b_form = []

    team_a_attack = []
    team_b_attack = []

    team_a_defense = []
    team_b_defense = []

    total = len(df)

    for idx, row in df.iterrows():

        if idx % 1000 == 0:

            print(
                f"{idx}/{total}"
            )

        current_date = row["date"]

        team_a = row["home_team"]
        team_b = row["away_team"]

        history_a = get_team_history(
            df,
            team_a,
            current_date
        )

        history_b = get_team_history(
            df,
            team_b,
            current_date
        )

        team_a_form.append(
            calculate_form(
                team_a,
                history_a
            )
        )

        team_b_form.append(
            calculate_form(
                team_b,
                history_b
            )
        )

        team_a_attack.append(
            attack_strength(
                team_a,
                history_a
            )
        )

        team_b_attack.append(
            attack_strength(
                team_b,
                history_b
            )
        )

        team_a_defense.append(
            defense_strength(
                team_a,
                history_a
            )
        )

        team_b_defense.append(
            defense_strength(
                team_b,
                history_b
            )
        )

    df["team_a_form"] = team_a_form
    df["team_b_form"] = team_b_form

    df["team_a_attack"] = team_a_attack
    df["team_b_attack"] = team_b_attack

    df["team_a_defense"] = team_a_defense
    df["team_b_defense"] = team_b_defense

    df.to_csv(
        "team_strength_dataset.csv",
        index=False
    )

    print(
        "\nteam_strength_dataset.csv created successfully"
    )


if __name__ == "__main__":

    build_team_strength_dataset()