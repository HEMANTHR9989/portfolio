# Naive Bayes Classification

Classify Iris species with Gaussian Naive Bayes, which models each feature distribution within each class.

- Dataset and source: scikit-learn `load_iris()` ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-plants-dataset)).
- Approach: use a stratified split, train GaussianNB, and evaluate predictions with class metrics and a confusion matrix.
- Technologies: Python, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: Bayes' rule, class-conditional feature distributions, and multiclass metrics.
- Limitations: the conditional-independence assumption is a simplification of how flower measurements relate.
- Retrospective curriculum date: 2023-04-12 (week 11).


