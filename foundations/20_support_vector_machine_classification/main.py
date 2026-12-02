import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Load diagnostic measurements and split while retaining both class proportions.
cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# SVM depends on feature scale, so fit the scaler only on training rows.
model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, target_names=cancer.target_names))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=cancer.target_names)
plt.title("Support vector machine classification")
plt.tight_layout()
plt.show()
