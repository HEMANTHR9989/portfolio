# Support Vector Machine Classification

Fit a radial-basis support vector classifier on diagnostic measurements after training-fitted feature scaling.

- Dataset and source: scikit-learn breast cancer dataset (`load_breast_cancer()`), [documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset).
- Approach: make a stratified split, scale features in a pipeline, fit SVC, and review test classification metrics.
- Technologies: Python, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: margins, nonlinear kernels, and why SVM feature scaling matters.
- Limitations: hyperparameters are illustrative and no cross-validation is performed; this is not a medical tool.
- Retrospective curriculum date: 2023-04-05 (week 10).


