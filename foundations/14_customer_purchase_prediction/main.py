import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Read the single CSV included in the official UCI dataset archive.
data_url = "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip"
df = pd.read_csv(data_url, compression="zip")
print(df.head())
print(df["Revenue"].value_counts(normalize=True))

# Separate the purchase outcome and identify the numerical and categorical fields.
X = df.drop(columns="Revenue")
y = df["Revenue"].astype(int)
numeric_columns = X.select_dtypes(include="number").columns
categorical_columns = X.select_dtypes(exclude="number").columns
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Fit imputers, scaling, and category encoding on training data through the pipeline.
numeric_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
categorical_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
)
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
])
model = make_pipeline(preprocessor, LogisticRegression(max_iter=1000, class_weight="balanced"))
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, target_names=["No purchase", "Purchase"]))
ConfusionMatrixDisplay.from_predictions(y_test, predictions)
plt.tight_layout()
plt.show()
