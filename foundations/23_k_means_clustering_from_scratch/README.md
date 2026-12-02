# K-Means Clustering from Scratch

Implement K-means with NumPy by assigning rows to their nearest centroid and repeatedly averaging cluster members.

- Dataset and source: scikit-learn `load_wine()` ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset)); two measured features are used.
- Approach: standardize two features, initialize three centroids from observations, iterate assignments and means, then calculate within-cluster squared distance.
- Technologies: Python, NumPy, Matplotlib, scikit-learn for the dataset and scaling.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: Euclidean distance, centroid updates, convergence, and inertia.
- Limitations: a single random initialization can reach a local solution; the number of clusters is chosen in advance.
- Retrospective curriculum date: 2023-04-19 (week 12).


