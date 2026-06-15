import pandas as pd
import joblib
model = joblib.load("match_outcome_model.pkl")

team_1 = "Brazil"
team_2 = "Switzerland"

sample = pd.DataFrame({
    "elo_difference": [160],

    "form_difference": [4],

    "attack_difference": [1.1],

    "defense_difference": [-0.3],

    "abs_elo_difference": [160],

    "abs_form_difference": [4],

    "goal_balance": [1.1],

    "defense_balance": [0.3]
})

prediction = model.predict(sample)[0]

probabilities = model.predict_proba(sample)[0]

team_1_win = probabilities[0] * 100
draw = probabilities[1] * 100
team_2_win = probabilities[2] * 100

print("\nMATCH PREDICTION")
print("-" * 40)

print(f"{team_1} Win Probability : {team_1_win:.2f}%")
print(f"Draw Probability       : {draw:.2f}%")
print(f"{team_2} Win Probability : {team_2_win:.2f}%")

print("\nPredicted Outcome:")

if prediction == 0:
    print(f"{team_1} WIN")
elif prediction == 2:
    print(f"{team_2} WIN")
else:
    print("DRAW")