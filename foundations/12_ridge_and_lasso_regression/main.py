import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load all real diabetes measurements and separate the continuous target.
diabetes = load_diabetes(as_frame=True)
X = diabetes.data
y = diabetes.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale within each model pipeline so only training data determines scaling.
ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
lasso_model = make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=10000))
ridge_model.fit(X_train, y_train)
lasso_model.fit(X_train, y_train)

# Compare each regularized model on the same unseen rows.
for model_name, model in [("Ridge", ridge_model), ("Lasso", lasso_model)]:
    predictions = model.predict(X_test)
    print(model_name, "MAE:", mean_absolute_error(y_test, predictions))
    print(model_name, "R-squared:", r2_score(y_test, predictions))

# Show the Lasso coefficients to illustrate its shrinkage behavior.
lasso_coefficients = lasso_model.named_steps["lasso"].coef_
print(pd.Series(lasso_coefficients, index=X.columns))
