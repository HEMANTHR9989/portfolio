# Random Forest Classification

Classify diagnostic examples with an ensemble of decision trees and inspect its feature importance values.

- Dataset and source: scikit-learn breast cancer dataset (`load_breast_cancer()`), [documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset).
- Approach: stratified train/test split, fit a bounded 200-tree forest, report class metrics, and plot a confusion matrix.
- Technologies: Python, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: bagging, tree ensembles, feature importance, and classification evaluation.
- Limitations: dataset predictions are for learning and are not suitable for medical decisions.
- Retrospective curriculum date: 2023-04-05 (week 10).


