# House Price Prediction

Estimate California district median house values from census-derived housing features using a scaled linear regression model.

- Dataset and source: scikit-learn `fetch_california_housing()` ([documentation](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)); the dataset is downloaded on first run.
- Approach: hold out test rows, scale features within a pipeline fitted on training data, train linear regression, and report MAE and R-squared.
- Technologies: Python, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: regression workflow, preprocessing without leakage, and regression evaluation.
- Limitations: the target is in units of $100,000 and is capped; district-level data does not represent current individual home prices.
- Retrospective curriculum date: 2023-03-01 (week 5).


