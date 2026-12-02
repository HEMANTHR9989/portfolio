import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load a small public sample of the UCI Online Retail transactions.
data_url = "https://raw.githubusercontent.com/rkharwar-nv/dataset_analysis/main/samples/uci-online-retail-sample.csv"
transactions = pd.read_csv(data_url, encoding="latin1")
print(transactions.head())
print(transactions.isna().sum())

# Keep identified customers and positive purchases before aggregating behavior.
transactions = transactions.dropna(subset=["CustomerID"])
transactions = transactions[(transactions["Quantity"] > 0) & (transactions["UnitPrice"] > 0)]
transactions["InvoiceDate"] = pd.to_datetime(transactions["InvoiceDate"])
transactions["LineSpend"] = transactions["Quantity"] * transactions["UnitPrice"]
customer_summary = transactions.groupby("CustomerID").agg(
    total_spend=("LineSpend", "sum"),
    order_count=("InvoiceNo", "nunique"),
    average_unit_price=("UnitPrice", "mean"),
).dropna()

# Scale the behavior measurements before clustering customers.
scaler = StandardScaler()
scaled_customers = scaler.fit_transform(customer_summary)
model = KMeans(n_clusters=3, random_state=42, n_init=10)
customer_summary["cluster"] = model.fit_predict(scaled_customers)
print(customer_summary.groupby("cluster").mean())

# Plot customer frequency against spend to compare the assigned groups.
for cluster_id in sorted(customer_summary["cluster"].unique()):
    rows = customer_summary["cluster"] == cluster_id
    plt.scatter(customer_summary.loc[rows, "order_count"], customer_summary.loc[rows, "total_spend"], label=f"Cluster {cluster_id}")
plt.xlabel("Distinct invoices")
plt.ylabel("Total spend")
plt.title("Retail customers grouped by purchase behavior")
plt.legend()
plt.tight_layout()
plt.show()
