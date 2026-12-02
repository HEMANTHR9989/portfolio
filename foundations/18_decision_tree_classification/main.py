import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Load wine measurements and keep a stratified holdout for evaluation.
wine = load_wine(as_frame=True)
X = wine.data
y = wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Limit tree depth so the decision rules remain easier to inspect.
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, target_names=wine.target_names))

# Display both test errors and the learned shallow tree.
ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=wine.target_names)
plt.tight_layout()
plt.show()
plot_tree(model, feature_names=wine.feature_names, class_names=wine.target_names, filled=True)
plt.tight_layout()
plt.show()
