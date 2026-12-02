# Polynomial Regression

Fit a degree-two curve to one numerical feature by expanding it into polynomial terms before linear regression.

- Dataset and source: scikit-learn `load_diabetes()` ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)).
- Approach: hold out rows, create degree-two polynomial features, train linear regression, and evaluate test RMSE.
- Technologies: Python, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: nonlinear feature relationships and polynomial feature expansion.
- Limitations: a degree-two curve is a teaching example; the small dataset does not establish a causal relationship.
- Retrospective curriculum date: 2023-03-08 (week 6).


