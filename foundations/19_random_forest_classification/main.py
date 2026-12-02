import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split

# Load real diagnostic measurements and preserve the class balance in the split.
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Fit a forest of shallow trees to reduce reliance on one tree's choices.
model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, target_names=cancer.target_names))
print(model.feature_importances_)
ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=cancer.target_names)
plt.title("Random forest classification")
plt.tight_layout()
plt.show()
