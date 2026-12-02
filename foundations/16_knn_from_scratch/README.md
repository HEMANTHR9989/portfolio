# K-Nearest Neighbors from Scratch

Implement the KNN prediction rule with NumPy distances, neighbor selection, and majority voting.

- Dataset and source: scikit-learn `load_iris()` ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-plants-dataset)).
- Approach: split the data, scale from training rows, find the five nearest labeled examples for each test row, and vote for the most common class.
- Technologies: Python, NumPy, scikit-learn utilities for data, splitting, scaling, and metrics.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: Euclidean distance, nearest neighbors, majority voting, and feature scaling.
- Limitations: prediction is intentionally written as a simple loop and can be slow on large datasets.
- Retrospective curriculum date: 2023-03-22 (week 8).


