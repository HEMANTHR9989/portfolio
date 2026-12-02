# Ridge and Lasso Regression

Compare L2 and L1 regularized linear models on the same regression data split.

- Dataset and source: scikit-learn `load_diabetes()` ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)).
- Approach: fit feature scaling on training data inside pipelines, train Ridge and Lasso, compare MAE and R-squared, and inspect Lasso coefficients.
- Technologies: Python, pandas, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: regularization, coefficient shrinkage, and leakage-safe preprocessing.
- Limitations: alpha values are illustrative and are not tuned with cross-validation.
- Retrospective curriculum date: 2023-03-08 (week 6).


