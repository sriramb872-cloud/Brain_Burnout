
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "burnout_processed.csv"

MODEL_PATH = BASE_DIR / "model" / "random_forest_tuned.pkl"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

numeric_features = [
    "conflict_score",
    "leadership_score",
    "team_performance_score",
    "age"
]

categorical_features = [
    "gender",
    "education_level",
    "profession"
]

X = df[numeric_features + categorical_features]

y = df["burnout_score"]


# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),

        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# ==========================================
# 5. CREATE RANDOM FOREST PIPELINE
# ==========================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        ("regressor", RandomForestRegressor(
            random_state=42
        ))
    ]
)


# ==========================================
# 6. DEFINE HYPERPARAMETER GRID
# ==========================================

param_grid = {

    "regressor__n_estimators": [100, 200, 300, 500],

    "regressor__max_depth": [None, 5, 8, 10, 15],

    "regressor__min_samples_split": [2, 5, 10],

    "regressor__min_samples_leaf": [1, 2, 4, 5]

}


# ==========================================
# 7. CROSS VALIDATION
# ==========================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 8. GRID SEARCH
# ==========================================

grid_search = GridSearchCV(
    estimator=pipeline,

    param_grid=param_grid,

    cv=cv,

    scoring="neg_mean_absolute_error",

    n_jobs=-1,

    verbose=2
)

print("\nStarting Random Forest Hyperparameter Tuning...")

grid_search.fit(X_train, y_train)


# ==========================================
# 9. DISPLAY BEST PARAMETERS
# ==========================================

print("\n========== BEST HYPERPARAMETERS ==========")

print(grid_search.best_params_)

print("\nBest Cross Validation MAE:")

print(f"{-grid_search.best_score_:.3f}")


# ==========================================
# 10. GET BEST MODEL
# ==========================================

best_model = grid_search.best_estimator_


# ==========================================
# 11. FINAL TEST EVALUATION
# ==========================================

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)


print("\n========== TUNED MODEL TEST RESULTS ==========")

print(f"MAE:  {mae:.3f}")

print(f"MSE:  {mse:.3f}")

print(f"RMSE: {rmse:.3f}")

print(f"R2:   {r2:.3f}")


# ==========================================
# 12. SAVE TUNED MODEL
# ==========================================

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, MODEL_PATH)

print("\nTuned Random Forest model saved successfully!")

print("Model location:", MODEL_PATH)


# ==========================================
# 13. SAVE TUNING RESULTS
# ==========================================

results_df = pd.DataFrame(grid_search.cv_results_)

results_df = results_df.sort_values(
    by="rank_test_score"
)

RESULTS_PATH = BASE_DIR / "model" / "random_forest_tuning_results.csv"

results_df.to_csv(RESULTS_PATH, index=False)

print("\nTuning results saved successfully!")

print("Results location:", RESULTS_PATH)
