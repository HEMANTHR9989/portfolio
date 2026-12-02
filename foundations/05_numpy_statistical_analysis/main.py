import numpy as np
from sklearn.datasets import load_diabetes

# Use a real, built-in health dataset and work with its numerical arrays.
diabetes = load_diabetes()
feature_names = diabetes.feature_names
features = diabetes.data
target = diabetes.target

# Calculate common summaries for the body-mass-index feature and disease measure.
bmi_index = feature_names.index("bmi")
bmi_values = features[:, bmi_index]
print("BMI mean:", np.mean(bmi_values))
print("BMI median:", np.median(bmi_values))
print("BMI standard deviation:", np.std(bmi_values))
print("BMI quartiles:", np.percentile(bmi_values, [25, 50, 75]))
print("Target mean:", np.mean(target))
print("BMI-target correlation:", np.corrcoef(bmi_values, target)[0, 1])

# Compare several feature means using NumPy's axis argument.
print("Feature means:", np.mean(features, axis=0))
print("Feature ranges:", np.ptp(features, axis=0))
