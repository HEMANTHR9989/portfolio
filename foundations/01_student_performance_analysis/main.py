import pandas as pd
import matplotlib.pyplot as plt

# Read the UCI mathematics-course data; fields are separated with semicolons.
data_url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
df = pd.read_csv(data_url, compression="zip", sep=";")

# Inspect rows, types, and missing values before drawing conclusions.
print(df.head())
print(df.info())
print(df.isna().sum())

# Compare final grades across school and study-time groups.
print(df.groupby("school")["G3"].agg(["mean", "median", "count"]))
print(df.groupby("studytime")["G3"].mean())

# Show how earlier period grades relate to the final grade.
print(df[["G1", "G2", "G3"]].corr())
df.boxplot(column="G3", by="studytime")
plt.title("Final grade by weekly study time")
plt.suptitle("")
plt.xlabel("Study-time category")
plt.ylabel("Final grade")
plt.tight_layout()
plt.show()
