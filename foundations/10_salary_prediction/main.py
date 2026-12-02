import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Load the public salary dataset and use its verified column names.
data_url = "https://raw.githubusercontent.com/ybifoundation/Dataset/main/Salary%20Data.csv"
df = pd.read_csv(data_url)
X = df[["Experience Years"]]
y = df["Salary"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Train a simple model using experience years as the only predictor.
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Mean absolute error:", mean_absolute_error(y_test, predictions))
print("R-squared:", r2_score(y_test, predictions))

# Display the test observations and predictions on the same axes.
plt.scatter(X_test["Experience Years"], y_test, label="Actual")
plt.scatter(X_test["Experience Years"], predictions, label="Predicted", marker="x")
plt.xlabel("Experience (years)")
plt.ylabel("Salary")
plt.title("Salary prediction from experience")
plt.legend()
plt.tight_layout()
plt.show()
