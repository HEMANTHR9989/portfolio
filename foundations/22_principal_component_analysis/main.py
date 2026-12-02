import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load the wine measurements and keep their known cultivar labels for plotting.
wine = load_wine(as_frame=True)
X = wine.data
y = wine.target

# Standardize features before finding the directions of greatest variance.
scaled_features = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
components = pca.fit_transform(scaled_features)
print("Explained variance ratios:", pca.explained_variance_ratio_)
print("Total variance retained:", pca.explained_variance_ratio_.sum())

# Plot the two-component representation, colored by the known class.
for class_id, class_name in enumerate(wine.target_names):
    class_rows = y == class_id
    plt.scatter(components[class_rows, 0], components[class_rows, 1], label=class_name)
plt.xlabel("Principal component 1")
plt.ylabel("Principal component 2")
plt.title("Wine measurements projected with PCA")
plt.legend()
plt.tight_layout()
plt.show()
