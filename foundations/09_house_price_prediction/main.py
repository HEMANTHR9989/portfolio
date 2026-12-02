import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Fetch the real California housing dataset and separate its target.
housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features using training rows only, then fit linear regression.
model = make_pipeline(StandardScaler(), LinearRegression())
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Mean absolute error (target units):", mean_absolute_error(y_test, predictions))
print("R-squared:", r2_score(y_test, predictions))

# A scatter plot shows how closely predictions follow observed values.
plt.scatter(y_test, predictions, alpha=0.25)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.xlabel("Actual median house value")
plt.ylabel("Predicted median house value")
plt.title("California housing: actual vs predicted")
plt.tight_layout()
plt.show()
