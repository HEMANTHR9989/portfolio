# Data Cleaning and Missing Value Treatment

Inspect and impute missing passenger ages and embarkation ports in a public Titanic dataset.

- Dataset and source: [Titanic CSV](https://raw.githubusercontent.com/justmarkham/DAT8/master/data/titanic.csv); the script uses `Age`, `Fare`, and `Embarked`.
- Approach: inspect missingness, fill numeric values with the median and categories with the most common value, then compare age distributions.
- Technologies: Python, pandas, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: missingness inspection and simple imputation.
- Limitations: imputing the full table is for demonstrating cleaning only; in a predictive workflow, imputer statistics must be learned from training rows only.
- Retrospective curriculum date: 2023-02-08 (week 2).
