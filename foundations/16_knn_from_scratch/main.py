import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Split the real Iris dataset before fitting a scaler.
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# For each test row, find its nearest training rows by Euclidean distance.
neighbors_count = 5
predictions = []
for test_row in X_test:
    distances = np.sqrt(np.sum((X_train - test_row) ** 2, axis=1))
    nearest_indices = np.argsort(distances)[:neighbors_count]
    nearest_labels = y_train[nearest_indices]
    label_counts = np.bincount(nearest_labels, minlength=len(iris.target_names))
    predictions.append(np.argmax(label_counts))
predictions = np.array(predictions)

# Report classification performance on examples not used for fitting.
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
