
from pathlib import Path

import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from data_preparation import X_scaled, df, scaler

BASE_DIR = Path(__file__).resolve().parent.parent

model_url = BASE_DIR / "clustering" / "kmeans.pkl"

# K-Means model
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train model
clusters = model.fit_predict(X_scaled)


# Evaluation
silhouette = silhouette_score(X_scaled, clusters)
davies_bouldin = davies_bouldin_score(X_scaled, clusters)
calinski_harabasz = calinski_harabasz_score(X_scaled, clusters)


# Add cluster labels to dataset
df["cluster"] = clusters


# Results
print("===== KMEANS CLUSTERING RESULTS =====")

print("Number of clusters:", len(set(clusters)))
print("Silhouette Score:", round(silhouette, 3))
print("Davies-Bouldin Score:", round(davies_bouldin, 3))
print("Calinski-Harabasz Score:", round(calinski_harabasz, 3))

print("\nCluster Distribution:")
print(df["cluster"].value_counts().sort_index())


# Save model
joblib.dump(model, model_url)

print("\nModel saved successfully!")

import joblib

scaler_url = BASE_DIR / "clustering" / "scaler.pkl"

joblib.dump(scaler, scaler_url)

print("Scaler saved successfully!")