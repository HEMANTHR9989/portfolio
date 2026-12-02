# Decision Tree Classification

Classify wine cultivar labels from chemical measurements using a shallow decision tree.

- Dataset and source: scikit-learn `load_wine()` ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset)).
- Approach: split the labeled observations, fit a depth-limited tree, report classification metrics, and visualize the tree and confusion matrix.
- Technologies: Python, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: decision rules, tree depth, multiclass classification, and overfitting control.
- Limitations: a shallow tree is easier to explain but may not capture every pattern in the data.
- Retrospective curriculum date: 2023-03-29 (week 10).

