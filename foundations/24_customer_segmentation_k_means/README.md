# Customer Segmentation Using K-Means

Group retail customers by purchase frequency, total spend, and average unit price using K-means.

- Dataset and source: 500-row sample of the UCI Online Retail data, shared in [dataset_analysis](https://github.com/rkharwar-nv/dataset_analysis); fields include `InvoiceNo`, `Quantity`, `InvoiceDate`, `UnitPrice`, and `CustomerID`.
- Approach: remove anonymous customers and non-positive transactions, aggregate customer behavior, standardize features, and fit three clusters.
- Technologies: Python, pandas, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: customer-level aggregation, feature scaling, and unsupervised segmentation.
- Limitations: this small sample is not the full UCI dataset; clusters are descriptive groups, not validated customer types.
- Retrospective curriculum date: 2023-04-19 (week 12).


