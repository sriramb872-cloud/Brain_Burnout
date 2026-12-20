
from pathlib import Path

import pandas as pd
import joblib

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from data_preparation import X_scaled, df


BASE_DIR = Path(__file__).resolve().parent.parent

# Hierarchical Clustering model
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

# Train model
clusters = model.fit_predict(X_scaled)


# Evaluation
silhouette = silhouette_score(X_scaled, clusters)
davies_bouldin = davies_bouldin_score(X_scaled, clusters)
calinski_harabasz = calinski_harabasz_score(X_scaled, clusters)


# Add cluster labels
df["cluster"] = clusters


# Results
print("===== HIERARCHICAL CLUSTERING RESULTS =====")

print("Number of clusters:", len(set(clusters)))
print("Silhouette Score:", round(silhouette, 3))
print("Davies-Bouldin Score:", round(davies_bouldin, 3))
print("Calinski-Harabasz Score:", round(calinski_harabasz, 3))


# Save cluster assignments
df.to_csv(BASE_DIR / "clustering" / "hierarchical_results.csv", index=False)

print("\nCluster results saved successfully!")
