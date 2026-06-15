import pandas as pd

df = pd.read_csv(
    "team_strength_dataset.csv"
)

# ===============================
# DIFFERENCE FEATURES
# ===============================

df["elo_difference"] = (
    df["team_a_elo"]
    - df["team_b_elo"]
)

df["form_difference"] = (
    df["team_a_form"]
    - df["team_b_form"]
)

df["attack_difference"] = (
    df["team_a_attack"]
    - df["team_b_attack"]
)

df["defense_difference"] = (
    df["team_a_defense"]
    - df["team_b_defense"]
)

df["abs_elo_difference"] = (
    abs(df["elo_difference"])
)

df["abs_form_difference"] = (
    abs(df["form_difference"])
)

df["goal_balance"] = (
    abs(df["attack_difference"])
)

df["defense_balance"] = (
    abs(df["defense_difference"])
)

# ===============================
# TARGET
# ===============================

target = []

for _, row in df.iterrows():

    if row["home_score"] > row["away_score"]:

        target.append(0)

    elif row["home_score"] < row["away_score"]:

        target.append(2)

    else:

        target.append(1)

df["target"] = target

# ===============================
# FINAL DATASET
# ===============================

final_df = df[
    [
        "elo_difference",
        "form_difference",
        "attack_difference",
        "defense_difference",

        "abs_elo_difference",
        "abs_form_difference",
        "goal_balance",
        "defense_balance",

        "target"
    ]
]

final_df.to_csv("final_feature_dataset.csv",index=False)
print( "\nfinal_feature_dataset.csv created successfully")
print("\nShape:",final_df.shape)