import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Use one real feature so the linear regression math stays easy to follow.
diabetes = load_diabetes()
bmi_index = diabetes.feature_names.index("bmi")
X = diabetes.data[:, bmi_index]
y = diabetes.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Add a column of ones so the intercept is learned with the slope.
X_train_with_intercept = np.column_stack((np.ones(len(X_train)), X_train))
X_test_with_intercept = np.column_stack((np.ones(len(X_test)), X_test))
weights = np.zeros(2)
learning_rate = 0.05

# Gradient descent minimizes the mean squared error using its derivative.
for step in range(5000):
    predictions = X_train_with_intercept @ weights
    errors = predictions - y_train
    gradient = (2 / len(y_train)) * (X_train_with_intercept.T @ errors)
    weights -= learning_rate * gradient

# Evaluate test predictions and display the learned line.
test_predictions = X_test_with_intercept @ weights
print("Intercept:", weights[0])
print("Slope:", weights[1])
print("Test RMSE:", np.sqrt(mean_squared_error(y_test, test_predictions)))
plt.scatter(X_test, y_test, alpha=0.6, label="Actual")
order = np.argsort(X_test)
plt.plot(X_test[order], test_predictions[order], color="red", label="Learned line")
plt.xlabel("Standardized BMI feature")
plt.ylabel("Diabetes disease measure")
plt.title("Linear regression learned with gradient descent")
plt.legend()
plt.tight_layout()
plt.show()
