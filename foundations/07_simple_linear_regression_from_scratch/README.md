# Simple Linear Regression from Scratch

Fit a straight line to one feature by implementing the intercept, slope updates, and mean-squared-error gradient with NumPy.

- Dataset and source: scikit-learn `load_diabetes()` dataset ([documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)); body-mass-index feature and continuous target.
- Approach: make a train/test split, optimize two weights with batch gradient descent, and evaluate test RMSE.
- Technologies: Python, NumPy, Matplotlib, scikit-learn for data splitting and evaluation.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: linear model equation, gradients, learning rate, and holdout evaluation.
- Limitations: the single feature is standardized and the learned line is not a clinical prediction tool.
- Retrospective curriculum date: 2023-02-22 (week 4).


