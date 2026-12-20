
from pathlib import Path

import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture

from data_preparation import X_scaled, df


BASE_DIR = Path(__file__).resolve().parent.parent

# Create clustering models
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
hierarchical = AgglomerativeClustering(n_clusters=3, linkage="ward")
dbscan = DBSCAN(eps=0.8, min_samples=5)
gmm = GaussianMixture(n_components=3, random_state=42)


# Generate cluster labels
results = df.copy()

results["kmeans_cluster"] = kmeans.fit_predict(X_scaled)
results["hierarchical_cluster"] = hierarchical.fit_predict(X_scaled)
results["dbscan_cluster"] = dbscan.fit_predict(X_scaled)
results["gmm_cluster"] = gmm.fit_predict(X_scaled)


# Features for cluster analysis
profile_columns = [
    "burnout_score",
    "conflict_score",
    "leadership_score",
    "team_performance_score",
    "age"
]


# Analyze each model
models = [
    "kmeans_cluster",
    "hierarchical_cluster",
    "dbscan_cluster",
    "gmm_cluster"
]

for model_name in models:

    print(f"\n===== {model_name.upper()} ANALYSIS =====")

    profile = results.groupby(model_name)[profile_columns].mean().round(2)

    profile["people"] = results.groupby(model_name).size()

    print(profile)


# Save results
results.to_csv(
    BASE_DIR  / "clustering" / "cluster_analysis.csv",
    index=False
)

print("\nCluster analysis saved successfully!")
