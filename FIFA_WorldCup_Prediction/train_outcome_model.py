import pandas as pd
import joblib

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.utils.class_weight import(compute_sample_weight)

# =====================================================
# LOAD DATASET
# =====================================================

print("Loading dataset...")

df = pd.read_csv(
    "final_feature_dataset.csv"
)

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

# =====================================================
# FEATURE COLUMNS
# =====================================================

feature_columns = [

    "elo_difference",

    "form_difference",

    "attack_difference",

    "defense_difference",

    "abs_elo_difference",

    "abs_form_difference",

    "goal_balance",

    "defense_balance"
]

# =====================================================
# CHRONOLOGICAL SPLIT
# =====================================================

print("\nSplitting data...")

train_size = int(len(df) * 0.8)

train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]

X_train = train_df[feature_columns]
y_train = train_df["target"]

X_test = test_df[feature_columns]
y_test = test_df["target"]

print("\nTraining Shape:")
print(X_train.shape)

print("\nTesting Shape:")
print(X_test.shape)

# =====================================================
# CLASS BALANCING
# =====================================================

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# =====================================================
# MODEL
# =====================================================

print("\nCreating Model...")

model = XGBClassifier(

    objective="multi:softprob",

    num_class=3,

    n_estimators=100,

    max_depth=5,

    learning_rate=0.1,

    subsample=0.8,

    colsample_bytree=0.8,

    random_state=42,

    eval_metric="mlogloss"
)

# =====================================================
# TRAINING
# =====================================================

print("\nTraining Model...")

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

print("Training Complete!")

# =====================================================
# PREDICTIONS
# =====================================================

print("\nMaking Predictions...")

y_pred = model.predict(
    X_test
)

# =====================================================
# EVALUATION
# =====================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

importance_df = pd.DataFrame({

    "Feature": feature_columns,

    "Importance": model.feature_importances_

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:\n")

print(importance_df)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(model,"match_outcome_model.pkl")
print("\nModel saved as match_outcome_model.pkl")