
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR


# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "burnout_processed.csv"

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
# 5. PIPELINE CREATION
# ==========================================

def make_pipeline(regressor):

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ]
    )

    return model


# ==========================================
# 6. DEFINE FIVE MODELS
# ==========================================

models = {

    "Linear Regression": make_pipeline(
        LinearRegression()
    ),

    "Random Forest": make_pipeline(
        RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            random_state=42
        )
    ),

    "Decision Tree": make_pipeline(
        DecisionTreeRegressor(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        )
    ),

    "Gradient Boosting": make_pipeline(
        GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    ),

    "SVR": make_pipeline(
        SVR(
            kernel="rbf",
            C=1.0,
            epsilon=0.1
        )
    )

}


# ==========================================
# 7. 5-FOLD CROSS VALIDATION
# ==========================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 8. EVALUATE ALL MODELS
# ==========================================

results = []

print("\n========== CROSS VALIDATION RESULTS ==========")

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,

        scoring={
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2"
        },

        n_jobs=-1
    )

    mae = -scores["test_mae"].mean()
    mse = -scores["test_mse"].mean()
    rmse = -scores["test_rmse"].mean()
    r2 = scores["test_r2"].mean()
    r2_std = scores["test_r2"].std()

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "R2_STD": r2_std
    })

    print(f"\n========== {name} ==========")

    print(f"MAE:  {mae:.3f}")
    print(f"MSE:  {mse:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R2:   {r2:.3f}")
    print(f"R2 Standard Deviation: {r2_std:.3f}")


# ==========================================
# 9. COMPARE ALL MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="R2",
    ascending=False
)

print("\n\n========== FINAL MODEL COMPARISON ==========")

print(results_df.to_string(index=False))


# ==========================================
# 10. SAVE RESULTS
# ==========================================

RESULTS_PATH = BASE_DIR / "model" / "cross_validation_results.csv"

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(RESULTS_PATH, index=False)

print("\nCross-validation results saved successfully!")
print("Saved at:", RESULTS_PATH)
