
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load dataset
data_path = "D:/ML-Student-Prediction/Project/data/burnout_processed.csv"
df = pd.read_csv(data_path)


# Select features and target
X = df[
    [
        "conflict_score",
        "leadership_score",
        "team_performance_score",
        "age",
        "gender",
        "education_level",
        "profession"
    ]
]

y = df["burnout_score"]


# Separate numerical and categorical columns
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


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# Create model pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ]
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# Train model
model.fit(X_train, y_train)


# Predictions
predictions = model.predict(X_test)


# Evaluation
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)


print("===== BURNOUT REGRESSION RESULTS =====")
print(f"MAE:  {mae:.3f}")
print(f"MSE:  {mse:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2:   {r2:.3f}")


# Save model
model_path = Path(__file__).resolve().parent / "GradientBoostingRegressor_burnout_regression.pkl"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
