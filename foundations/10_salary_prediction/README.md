# Salary Prediction

Estimate salary from years of experience with a one-feature linear regression model.

- Dataset and source: [YBI Foundation salary CSV](https://raw.githubusercontent.com/ybifoundation/Dataset/main/Salary%20Data.csv), using `Experience Years` and `Salary`.
- Approach: split the data, train a linear model, calculate MAE and R-squared, and compare test predictions with observed salaries.
- Technologies: Python, pandas, Matplotlib, scikit-learn.
- Run: `pip install -r requirements.txt`, then `python main.py`.
- Concepts learned: supervised regression, holdout evaluation, and predictions.
- Limitations: the sample is small and does not account for location, role, or current salary-market conditions.
- Retrospective curriculum date: 2023-03-01 (week 5).


