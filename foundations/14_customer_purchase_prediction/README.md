# Customer Purchase Prediction

Predict whether an online shopping session ends in a purchase using session behavior and visitor attributes.

- Dataset and source: [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset); the archive CSV includes `Revenue` as the outcome.
- Approach: split with stratification, impute and scale numeric fields, one-hot encode categories, fit logistic regression, and report classification metrics.
- Technologies: Python, pandas, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: binary classification, categorical preprocessing, class imbalance, and leakage-safe pipelines.
- Limitations: session data is historical and predictive performance may change with visitor behavior.
- Retrospective curriculum date: 2023-03-15 (week 7).


