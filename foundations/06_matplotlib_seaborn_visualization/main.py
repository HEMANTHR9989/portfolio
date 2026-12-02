import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Turn the real, built-in Iris measurements into a labeled DataFrame.
iris = load_iris(as_frame=True)
df = iris.frame.rename(columns={
    "sepal length (cm)": "sepal_length_cm",
    "sepal width (cm)": "sepal_width_cm",
    "petal length (cm)": "petal_length_cm",
    "petal width (cm)": "petal_width_cm",
})
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
print(df.head())
print(df.isna().sum())

# Plot the relationship between petal dimensions for each flower species.
sns.scatterplot(data=df, x="petal_length_cm", y="petal_width_cm", hue="species")
plt.title("Iris petal measurements by species")
plt.tight_layout()
plt.show()

# Compare the distribution of sepal lengths across the three species.
sns.boxplot(data=df, x="species", y="sepal_length_cm")
plt.title("Sepal length by species")
plt.tight_layout()
plt.show()
