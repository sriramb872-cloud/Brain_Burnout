
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


# BASE_DIR = Path(__file__).resolve().parent.parent

# data_url = BASE_DIR / "data" / "burnout_radar_clean.csv"

df = pd.read_csv("D:/ML-Student-Prediction/Project/data/burnout_processed.csv")


# Features for clustering
features = [
    "conflict_score",
    "leadership_score",
    "team_performance_score",
    "age"
]

X = df[features]


# Standardization
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


print("===== CLUSTERING DATA PREPARATION =====")
print("Dataset shape:", df.shape)
print("Features:", features)
print("Scaled data shape:", X_scaled.shape)
