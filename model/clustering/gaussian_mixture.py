
from pathlib import Path

import pandas as pd
import joblib

from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from data_preparation import X_scaled, df


BASE_DIR = Path(__file__).resolve().parent.parent

model_url = BASE_DIR  / "clustering" / "gaussian_mixture.pkl"

# Gaussian Mixture Model
model = GaussianMixture(
    n_components=3,
    random_state=42
)

# Train model
model.fit(X_scaled)

# Predict clusters
clusters = model.predict(X_scaled)


# Evaluation
silhouette = silhouette_score(X_scaled, clusters)
davies_bouldin = davies_bouldin_score(X_scaled, clusters)
calinski_harabasz = calinski_harabasz_score(X_scaled, clusters)


# Add cluster labels
df["cluster"] = clusters


# Results
print("===== GAUSSIAN MIXTURE MODEL RESULTS =====")

print("Number of clusters:", len(set(clusters)))
print("Silhouette Score:", round(silhouette, 3))
print("Davies-Bouldin Score:", round(davies_bouldin, 3))
print("Calinski-Harabasz Score:", round(calinski_harabasz, 3))


# Save model
joblib.dump(model, model_url)

print("\nModel saved successfully!")
