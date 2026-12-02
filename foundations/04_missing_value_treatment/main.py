import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer

# Load the public Titanic passenger data, which includes missing age and port values.
data_url = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/titanic.csv"
df = pd.read_csv(data_url)
print(df.head())
print(df.info())
print(df.isna().sum())

# Keep a small set of columns and fill numeric and categorical gaps separately.
passengers = df[["Survived", "Pclass", "Age", "Fare", "Embarked"]].copy()
numeric_columns = ["Age", "Fare"]
categorical_columns = ["Embarked"]
numeric_imputer = SimpleImputer(strategy="median")
categorical_imputer = SimpleImputer(strategy="most_frequent")
passengers[numeric_columns] = numeric_imputer.fit_transform(passengers[numeric_columns])
passengers[categorical_columns] = categorical_imputer.fit_transform(passengers[categorical_columns])
print(passengers.isna().sum())

# Compare the age distribution before and after filling missing values.
plt.hist(df["Age"].dropna(), bins=25, alpha=0.7, label="Observed ages")
plt.hist(passengers["Age"], bins=25, alpha=0.5, label="After median fill")
plt.xlabel("Age")
plt.ylabel("Passenger count")
plt.title("Age values before and after missing-value treatment")
plt.legend()
plt.tight_layout()
plt.show()
