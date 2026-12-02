import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

# Use two wine measurements so clusters can be plotted on a flat chart.
wine = load_wine(as_frame=True)
X = wine.data[["alcohol", "color_intensity"]].to_numpy()
X = StandardScaler().fit_transform(X)
cluster_count = 3
random_generator = np.random.default_rng(42)
centroids = X[random_generator.choice(len(X), size=cluster_count, replace=False)]

# Alternate nearest-centroid assignments and centroid means to minimize inertia.
for iteration in range(100):
    distances = np.sqrt(((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
    cluster_labels = np.argmin(distances, axis=1)
    updated_centroids = centroids.copy()
    for cluster_id in range(cluster_count):
        assigned_rows = X[cluster_labels == cluster_id]
        if len(assigned_rows) > 0:
            updated_centroids[cluster_id] = assigned_rows.mean(axis=0)
    if np.allclose(updated_centroids, centroids):
        break
    centroids = updated_centroids

# Calculate the within-cluster squared distance and inspect the final groups.
final_distances = X - centroids[cluster_labels]
inertia = np.sum(final_distances ** 2)
print("Iterations:", iteration + 1)
print("Within-cluster sum of squares:", inertia)

# Plot each assigned group and the learned centers.
for cluster_id in range(cluster_count):
    rows = cluster_labels == cluster_id
    plt.scatter(X[rows, 0], X[rows, 1], label=f"Cluster {cluster_id}")
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", color="black", label="Centroids")
plt.xlabel("Standardized alcohol")
plt.ylabel("Standardized color intensity")
plt.title("K-means clustering implemented with NumPy")
plt.legend()
plt.tight_layout()
plt.show()
