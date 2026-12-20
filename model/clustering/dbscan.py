
from pathlib import Path

import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from data_preparation import X_scaled, df


BASE_DIR = Path(__file__).resolve().parent.parent

# DBSCAN model
model = DBSCAN(
    eps=0.8,
    min_samples=5
)

# Train model
clusters = model.fit_predict(X_scaled)


# Evaluation
df["cluster"] = clusters

# Remove noise points (-1) for evaluation
valid_points = clusters != -1
valid_clusters = clusters[valid_points]

print("===== DBSCAN CLUSTERING RESULTS =====")

print("Number of clusters:", len(set(clusters)) - (1 if -1 in clusters else 0))
print("Noise points:", list(clusters).count(-1))

if len(set(valid_clusters)) > 1:
    X_valid = X_scaled[valid_points]

    print("Silhouette Score:", round(silhouette_score(X_valid, valid_clusters), 3))
    print("Davies-Bouldin Score:", round(davies_bouldin_score(X_valid, valid_clusters), 3))
    print("Calinski-Harabasz Score:", round(calinski_harabasz_score(X_valid, valid_clusters), 3))
else:
    print("Not enough clusters for evaluation.")


# Save results
df.to_csv(BASE_DIR / "clustering" / "dbscan_results.csv", index=False)

print("\nCluster results saved successfully!")
