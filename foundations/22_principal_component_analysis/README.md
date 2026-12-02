# Principal Component Analysis

Reduce standardized wine measurements to two principal components and compare the projection with known cultivar labels.

- Dataset and source: scikit-learn `load_wine()` ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset)).
- Approach: standardize features, fit two-component PCA, report retained variance, and visualize the projection.
- Technologies: Python, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: variance, orthogonal components, dimensionality reduction, and scaling.
- Limitations: the projection preserves only two dimensions and may hide class structure in other directions.
- Retrospective curriculum date: 2023-04-12 (week 11).


