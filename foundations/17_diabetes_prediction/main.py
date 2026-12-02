import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Turn the continuous disease measure into a clearly defined binary teaching target.
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame
threshold = df["target"].median()
y = (df["target"] >= threshold).astype(int)
X = df.drop(columns="target")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features using the training rows and fit logistic regression.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Target threshold:", threshold)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, target_names=["Below median", "At or above median"]))
ConfusionMatrixDisplay.from_predictions(y_test, predictions)
plt.title("Diabetes dataset median split")
plt.tight_layout()
plt.show()
