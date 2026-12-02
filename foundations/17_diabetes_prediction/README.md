# Diabetes Prediction

Demonstrate binary classification by predicting whether the built-in diabetes measure is above the dataset median.

- Dataset and source: scikit-learn `load_diabetes()` ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)).
- Approach: define a median-based label, split data with stratification, scale within a training-fitted pipeline, and evaluate logistic regression.
- Technologies: Python, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: binary labels, stratified splits, scaling, and classification metrics.
- Limitations: the original dataset target is continuous; the median split is an educational proxy and is not a medical diagnosis.
- Retrospective curriculum date: 2023-03-29 (week 10).

