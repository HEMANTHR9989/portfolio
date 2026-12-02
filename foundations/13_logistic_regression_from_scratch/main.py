import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load real diagnostic measurements and hold out test examples.
cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.2, random_state=42, stratify=cancer.target
)

# Fit feature scaling only on the training examples.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_train = np.column_stack((np.ones(len(X_train)), X_train))
X_test = np.column_stack((np.ones(len(X_test)), X_test))
weights = np.zeros(X_train.shape[1])
learning_rate = 0.1

# Learn logistic-regression weights with the sigmoid and cross-entropy gradient.
for step in range(3000):
    scores = X_train @ weights
    probabilities = 1 / (1 + np.exp(-np.clip(scores, -30, 30)))
    gradient = X_train.T @ (probabilities - y_train) / len(y_train)
    weights -= learning_rate * gradient

# Convert probabilities into class labels and evaluate the held-out rows.
test_scores = X_test @ weights
test_probabilities = 1 / (1 + np.exp(-np.clip(test_scores, -30, 30)))
predictions = (test_probabilities >= 0.5).astype(int)
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
plt.imshow(confusion_matrix(y_test, predictions), cmap="Blues")
plt.title("Logistic regression confusion matrix")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.tight_layout()
plt.show()
