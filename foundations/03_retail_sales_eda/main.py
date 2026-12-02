import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the public Superstore CSV and check its fields before analysis.
data_url = "https://raw.githubusercontent.com/VineetkumarPrajapati/Superstore-Sales-Dashboard-Data/main/SuperStore_Sales_Dataset.csv"
df = pd.read_csv(data_url, encoding="latin1")
print(df.head())
print(df.info())
print(df.isna().sum())

# Compare total sales and profit by product category and region.
print(df.groupby("Category")[["Sales", "Profit"]].sum().sort_values("Sales", ascending=False))
print(df.groupby("Region")[["Sales", "Profit"]].sum())

# Visualize sales by category and the distribution of order values.
sns.barplot(data=df, x="Category", y="Sales", estimator=sum, errorbar=None)
plt.title("Total sales by product category")
plt.tight_layout()
plt.show()
sns.histplot(data=df, x="Sales", bins=40)
plt.title("Retail line-item sales distribution")
plt.tight_layout()
plt.show()
