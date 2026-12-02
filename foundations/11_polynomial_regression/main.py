import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# Use one real dataset feature to demonstrate a curved regression model.
diabetes = load_diabetes()
bmi_index = diabetes.feature_names.index("bmi")
X = diabetes.data[:, [bmi_index]]
y = diabetes.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# PolynomialFeatures creates powers of BMI; the scaler is not needed for degree two here.
model = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Test RMSE:", mean_squared_error(y_test, predictions) ** 0.5)

# Draw a smooth curve over the held-out observations.
curve_x = X_test[X_test[:, 0].argsort()]
curve_predictions = model.predict(curve_x)
plt.scatter(X_test[:, 0], y_test, alpha=0.6, label="Test observations")
plt.plot(curve_x[:, 0], curve_predictions, color="red", label="Polynomial fit")
plt.xlabel("Standardized BMI feature")
plt.ylabel("Diabetes disease measure")
plt.title("Degree-two polynomial regression")
plt.legend()
plt.tight_layout()
plt.show()
