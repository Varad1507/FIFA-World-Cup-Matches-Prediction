import pandas as pd

def clean_dataset():

    print("Loading dataset...")

    df = pd.read_csv("results.csv")

    print("Original Shape:", df.shape)

    df["date"] = pd.to_datetime(df["date"])

    df.drop_duplicates(inplace=True)

    df.dropna(inplace=True)

    df.sort_values("date", inplace=True)

    df.reset_index(drop=True, inplace=True)

    def match_result(row):

        if row["home_score"] > row["away_score"]:
            return "Home Win"

        elif row["home_score"] < row["away_score"]:
            return "Away Win"

        return "Draw"

    df["result"] = df.apply(match_result, axis=1)

    print("Cleaned Shape:", df.shape)

    df.to_csv(
        "cleaned_results.csv",
        index=False
    )

    print("\ncleaned_results.csv saved successfully")


if __name__ == "__main__":
    clean_dataset()