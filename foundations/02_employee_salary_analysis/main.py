import pandas as pd
import matplotlib.pyplot as plt

# Load the public salary survey sample and inspect its actual field names.
data_url = "https://raw.githubusercontent.com/ybifoundation/Dataset/main/Salary%20Data.csv"
df = pd.read_csv(data_url)
print(df.head())
print(df.info())
print(df.isna().sum())

# Summarize salary by years of experience to see the broad relationship.
experience_column = "Experience Years"
salary_column = "Salary"
print(df[[experience_column, salary_column]].describe())
print(df.groupby(pd.cut(df[experience_column], bins=5))[salary_column].mean())

# Plot the observations and their correlation for a quick visual check.
plt.scatter(df[experience_column], df[salary_column], alpha=0.7)
plt.title("Salary and years of experience")
plt.xlabel("Experience (years)")
plt.ylabel("Salary")
plt.tight_layout()
plt.show()
