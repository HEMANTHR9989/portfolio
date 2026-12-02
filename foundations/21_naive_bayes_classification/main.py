import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

# Load the real Iris measurements and create a stratified holdout.
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Gaussian Naive Bayes estimates a distribution for each feature and class.
model = GaussianNB()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, target_names=iris.target_names))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=iris.target_names)
plt.title("Gaussian Naive Bayes on Iris")
plt.tight_layout()
plt.show()
