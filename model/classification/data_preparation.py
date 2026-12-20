import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


# Load dataset
df = pd.read_csv("D:/ML-Student-Prediction/Project/data/burnout_processed.csv")


# Create classification target
df["burnout_category"] = pd.cut(
    df["burnout_score"],
    bins=[-float("inf"), 3.4, 4.4, float("inf")],
    labels=["Low", "Moderate", "High"]
)


# Define features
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


# Prepare X and y
X = df[numeric_features + categorical_features]
y = df["burnout_category"]


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("\nTraining category distribution:")
print(y_train.value_counts())