import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Load the real diabetes dataset as a DataFrame with named features.
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame
X = df.drop(columns="target")
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit an ordinary least-squares model using multiple measurements.
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Mean absolute error:", mean_absolute_error(y_test, predictions))
print("R-squared:", r2_score(y_test, predictions))
print(pd.Series(model.coef_, index=X.columns).sort_values())

# Compare predictions with actual values using a reference diagonal.
plt.scatter(y_test, predictions, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.xlabel("Actual target")
plt.ylabel("Predicted target")
plt.title("Multiple linear regression: actual vs predicted")
plt.tight_layout()
plt.show()
