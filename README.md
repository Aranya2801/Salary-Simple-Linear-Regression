# Salary vs Experience: a careful look at simple linear regression

[![tests](https://github.com/Aranya2801/Salary-Simple-Linear-Regression/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/Salary-Simple-Linear-Regression/actions/workflows/tests.yml)

Predicting salary from years of experience is usually the first regression
anyone does. This project started as exactly that (a 25-row Excel sheet) and
grew into a question I actually wanted answered:

> When can you trust the numbers that come out of a simple linear regression
> -- the slope, its confidence interval, and the prediction interval -- and
> when do they quietly go wrong?

To answer it I

1. wrote OLS for one predictor from scratch (`src/salreg/`), including
   t-tests, CI/PI bands, HC0/HC1/HC3 robust standard errors, leverage,
   studentized residuals and Cook's distance, and checked every number
   against `statsmodels` in the tests;
2. analysed two datasets with it -- the original 25 rows and a larger
   500-row dataset with extra columns;
3. ran a Monte Carlo study to measure how often the "95%" intervals really
   contain the truth when the textbook assumptions are broken.

The full write-up with all tables is in **[REPORT.md](REPORT.md)**.

## Main findings

**1. A high R² doesn't mean the line is right.** On the original data the
straight line has R² = 0.976, but Ramsey's RESET test rejects linearity
(F = 6.81, p = 0.016) and the Durbin-Watson statistic on residuals sorted by
experience is 1.10 -- neighbouring points sit on the same side of the line.
Salary growth slows down: a quadratic fit implies about 1.28 lakh/year of
growth at 1 year of experience but only about 0.74 lakh/year at 7.7 years,
and it lowers leave-one-out RMSE from 34.1k to 32.0k.

![original data](results/figures/orig_fit.png)

**2. On the 500-row data the simple model holds up.** All diagnostics pass
(Shapiro-Wilk p = 0.79, Breusch-Pagan p = 0.28, RESET p = 0.95). Repeated
10-fold CV gives out-of-fold R² = 0.816 and RMSE ≈ $8.5k against $20.3k for a
mean-only baseline, and a quadratic term doesn't help.

**3. The experience slope isn't confounded by the other columns.** Adding
industry, education, location, job title, gender, skill score and performance
rating moves the slope from $3,805 to $3,787 per year -- well inside the
original CI. The extra columns do explain something (nested F-test p < 1e-12)
but only add about 4 points of R². Adding *age* is the one thing that hurts:
it's correlated 0.915 with experience (VIF 6.1) and more than doubles the
slope's standard error without changing the conclusion.

![slope stability](results/figures/ext_slope_stability.png)

**4. Classical CIs break badly under heteroskedasticity, and more data
doesn't fix it.** In the simulation, when error variance grows with
experience, the nominal 95% slope CI covers the true slope only 71% of the
time at n = 25 and *64%* at n = 500. HC3 standard errors bring this back to
89-93%. With normal or heavy-tailed (t₃) errors the classical interval is fine.
The percentile pairs bootstrap under-covers at small n (0.92-0.93 at n = 25)
-- it's not a free fix.

![coverage](results/figures/coverage_slope.png)

**5. Prediction intervals are only correct on average.** Under the same
heteroskedastic setup, the 95% PI covers 100% of new people with 1 year of
experience but only about 66-69% of people with 15 years. The interval has one
width; the real spread doesn't.

## Repository layout

```
src/salreg/
    ols.py           SimpleOLS: fit, inference, CI/PI, robust SEs, influence
    diagnostics.py   Shapiro-Wilk, Jarque-Bera, Durbin-Watson, Breusch-Pagan, RESET
    resampling.py    pairs / residual bootstrap (vectorised), repeated k-fold CV
    plots.py         fit plot with bands, 2x2 residual diagnostics
    data.py          loaders for the two datasets
experiments/
    original_25.py   part 1: original data, functional form, influence
    extended_500.py  part 2: CV, sensitivity to controls, slope by industry
    coverage_sim.py  part 3: Monte Carlo coverage study
notebooks/
    01_first_look.ipynb   initial EDA
tests/              24 tests, numbers checked against statsmodels
results/            tables (.md / .csv) and figures written by the experiments
data/
    salary_original_25.xlsx   the original dataset
    salary_dataset.csv        500 rows, 10 columns (synthetic, see below)
```

## Running it

```bash
git clone https://github.com/Aranya2801/Salary-Simple-Linear-Regression.git
cd Salary-Simple-Linear-Regression
pip install -e ".[dev]"

pytest                               # tests
python experiments/original_25.py    # part 1
python experiments/extended_500.py   # part 2
python experiments/coverage_sim.py   # part 3, ~1 min
```

or just `make all`. Everything is seeded, so the numbers in `results/` should
reproduce exactly.

Using the model directly:

```python
from salreg import SimpleOLS
from salreg.data import load_extended

df = load_extended()
m = SimpleOLS().fit(df.years_experience, df.salary)
print(m.summary(xname="experience", yname="salary"))

pi = m.prediction_interval([5, 10])
print(pi.fit, pi.lower, pi.upper)
print(m.hc_se("HC3"))          # robust (intercept, slope) SEs
```

## About the data

- `salary_original_25.xlsx` -- 25 people, 1 to 7.7 years of experience. The
  currency isn't given in the file; the values look like annual salaries in
  INR, so I report them in lakh.
- `salary_dataset.csv` -- 500 rows with industry, education, location, job
  title, gender, age, skill score and performance rating. **This dataset is
  synthetic.** It's useful for studying the method, but things like job title
  are unrelated to experience (VPs average 4.3 years), so none of the
  results should be read as claims about real salaries.

## Limitations / what I'd do next

- Only one real dataset and it's tiny. The obvious next step is to repeat
  part 1 on a real public salary survey (e.g. Stack Overflow developer survey).
- The coverage study uses one heteroskedastic pattern (sd linear in x). It
  would be worth adding wild bootstrap and BCa intervals, and trying
  variance that peaks in the middle of the x range.
- For the heteroskedastic PI problem, a model for the variance (or
  conformalized quantile regression) is the proper fix -- not done here.

## References

- Kutner, Nachtsheim, Neter & Li, *Applied Linear Statistical Models*, 5th ed. -- diagnostics, Cook's distance
- MacKinnon & White (1985), "Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties", *J. Econometrics* 29 -- HC3
- Long & Ervin (2000), "Using heteroscedasticity consistent standard errors in the linear regression model", *The American Statistician* 54 -- why HC3 for small n
- Ramsey (1969), "Tests for specification errors in classical linear least-squares regression analysis", *JRSS B* 31 -- RESET
- Davison & Hinkley (1997), *Bootstrap Methods and their Application* -- residual vs pairs bootstrap

## License

MIT
