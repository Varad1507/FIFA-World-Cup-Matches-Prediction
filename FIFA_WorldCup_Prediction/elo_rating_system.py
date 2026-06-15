import pandas as pd

INITIAL_RATING = 1500

TOURNAMENT_WEIGHTS = {
    "FIFA World Cup": 60,
    "FIFA World Cup qualification": 40,
    "UEFA Euro": 50,
    "UEFA Euro qualification": 35,
    "Copa América": 45,
    "Friendly": 20
}

def get_k_factor(tournament):

    return TOURNAMENT_WEIGHTS.get(
        tournament,
        30
    )

def expected_score(rating_a, rating_b):

    return 1 / (
        1 + 10 ** ((rating_b - rating_a) / 400)
    )

def update_ratings(
    rating_a,
    rating_b,
    score_a,
    score_b,
    k_factor
):

    expected_a = expected_score(
        rating_a,
        rating_b
    )

    expected_b = expected_score(
        rating_b,
        rating_a
    )

    rating_a = (
        rating_a
        + k_factor * (score_a - expected_a)
    )

    rating_b = (
        rating_b
        + k_factor * (score_b - expected_b)
    )

    return rating_a, rating_b

def build_elo_dataset():

    df = pd.read_csv(
        "cleaned_results.csv"
    )

    df["date"] = pd.to_datetime(
        df["date"]
    )

    df.sort_values(
        "date",
        inplace=True
    )

    ratings = {}

    team_a_elo = []
    team_b_elo = []

    for _, row in df.iterrows():

        team_a = row["home_team"]
        team_b = row["away_team"]

        rating_a = ratings.get(
            team_a,
            INITIAL_RATING
        )

        rating_b = ratings.get(
            team_b,
            INITIAL_RATING
        )

        team_a_elo.append(rating_a)
        team_b_elo.append(rating_b)

        if row["home_score"] > row["away_score"]:

            score_a = 1
            score_b = 0

        elif row["home_score"] < row["away_score"]:

            score_a = 0
            score_b = 1

        else:

            score_a = 0.5
            score_b = 0.5

        k_factor = get_k_factor(
            row["tournament"]
        )

        new_a, new_b = update_ratings(
            rating_a,
            rating_b,
            score_a,
            score_b,
            k_factor
        )

        ratings[team_a] = new_a
        ratings[team_b] = new_b

    df["team_a_elo"] = team_a_elo
    df["team_b_elo"] = team_b_elo

    df.to_csv(
        "results_with_elo.csv",
        index=False
    )

    print(
        "results_with_elo.csv created successfully"
    )

if __name__ == "__main__":

    build_elo_dataset()