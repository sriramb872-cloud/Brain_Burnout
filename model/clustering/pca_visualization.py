
from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from data_preparation import X_scaled


BASE_DIR = Path(__file__).resolve().parent.parent

# Train K-Means
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = model.fit_predict(X_scaled)


# Apply PCA
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)


# Visualization
plt.figure(figsize=(9, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=40
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("K-Means Clustering - PCA Visualization")

plt.colorbar(label="Cluster")

plt.grid(True)

plt.show()


# Explained variance
print("===== PCA RESULTS =====")

print("PC1 Variance:", round(pca.explained_variance_ratio_[0], 3))
print("PC2 Variance:", round(pca.explained_variance_ratio_[1], 3))

print(
    "Total Variance Explained:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)
