# When can you trust a simple linear regression? Salary vs experience

*Aranya Ghosh*

All numbers below are produced by the scripts in `experiments/` (seed 2801);
the raw tables are in `results/`.

## 1. Motivation

"Salary ~ experience" is the standard first regression example. It almost
always gives a high R² and a very small p-value, and the analysis usually
stops there. But the things people actually use from a regression -- the
slope as "₹/$ per extra year", a confidence interval on it, and a range for
what a new person might earn -- depend on assumptions that R² says nothing
about.

I wanted to check three things:

- **RQ1.** Is the relationship actually linear, or does a high R² hide
  curvature? (original 25-row data)
- **RQ2.** Is the experience slope stable once other variables are
  controlled for, and is one slope enough for every industry? (500-row data)
- **RQ3.** How far off is the coverage of the usual 95% intervals when
  errors are heteroskedastic or heavy-tailed, and do robust SEs / the
  bootstrap fix it? (simulation)

## 2. Method

**Model.** $y_i = \beta_0 + \beta_1 x_i + \varepsilon_i$, fitted by OLS:

$$\hat\beta_1 = \frac{S_{xy}}{S_{xx}}, \quad \hat\beta_0 = \bar y - \hat\beta_1 \bar x, \quad
\hat\sigma^2 = \frac{\mathrm{SSE}}{n-2}, \quad \mathrm{SE}(\hat\beta_1) = \frac{\hat\sigma}{\sqrt{S_{xx}}}$$

CI for the mean and PI for a new observation at $x_0$:

$$\hat y_0 \pm t_{n-2,\,0.975}\,\hat\sigma\sqrt{c + \tfrac1n + \tfrac{(x_0-\bar x)^2}{S_{xx}}}, \qquad c = 0 \text{ (CI)},\ 1 \text{ (PI)}$$

**Robust SEs.** Sandwich estimator $(X^\top X)^{-1} X^\top \Omega X (X^\top X)^{-1}$
with $\Omega = \mathrm{diag}(e_i^2/(1-h_i)^2)$ for HC3 (MacKinnon & White, 1985).

**Diagnostics.** Shapiro-Wilk and Jarque-Bera on residuals; Breusch-Pagan
(Koenker's studentized form, $nR^2$ from $e^2 \sim x$); Ramsey RESET with
$\hat y^2$; Durbin-Watson on residuals **sorted by x** -- for cross-sectional
data a low value here signals missing curvature, not time correlation;
leverage $h_i$, externally studentized residuals, Cook's distance.

**Resampling.** Pairs bootstrap (resample rows) and residual bootstrap
(resample leverage-adjusted residuals, keep x fixed), both vectorised using the
closed-form slope. Leave-one-out errors use the PRESS identity
$e_i/(1-h_i)$, which is checked against explicit refitting in the tests.

**Validation of the code.** `tests/test_ols.py` compares coefficients, SEs,
p-values, CI/PI bands, HC0/HC1/HC3, leverage, studentized residuals and
Cook's D against `statsmodels` on both datasets (agreement to ~1e-10).

## 3. Data

| | original | extended |
|---|---|---|
| rows | 25 | 500 |
| experience range | 1.0 - 7.7 yrs | 0 - 24.8 yrs |
| salary | 3.25L - 9.51L (assumed INR) | $61.8k - $189k |
| other columns | none | industry, education, location, job title, gender, age, skill score, performance rating |
| source | original Excel sheet | synthetic |

The extended dataset is synthetic: job title has no relationship with
experience (see `notebooks/01_first_look.ipynb`), so it's used to study the
*method*, not to say anything about real pay.

## 4. Results

### 4.1 RQ1 -- original data: high R², wrong shape

$$\widehat{\text{salary}} = 222{,}625 + 100{,}211 \times \text{experience}, \qquad R^2 = 0.976,\ \hat\sigma = 32{,}735$$

| test | statistic | p |
|---|---:|---:|
| Shapiro-Wilk | 0.957 | 0.359 |
| Breusch-Pagan | 0.52 | 0.469 |
| RESET (ŷ²) | 6.81 | **0.016** |
| Durbin-Watson (sorted by x) | **1.10** | below d_L ≈ 1.29 for n = 25 |

Normality and constant variance are fine, but both RESET and the sorted DW
point the same way: the residuals are positive in the middle and negative at
both ends (`results/figures/orig_diagnostics.png`), the signature of a concave
curve fitted with a line. The five most influential rows by Cook's D are the
three highest-experience points (7.3-7.7 yrs) and two early-career points,
all *below* the line -- again the ends of a curve.

Comparing functional forms by leave-one-out RMSE:

| model | params | R² | AIC | LOO RMSE |
|---|---:|---:|---:|---:|
| quadratic | 3 | 0.982 | 519.0 | **31,971** |
| linear | 2 | 0.976 | 523.7 | 34,148 |
| √x | 2 | 0.973 | 527.5 | 38,072 |
| log x | 2 | 0.924 | 553.0 | 66,015 |

The quadratic is better by about 6% out of sample. Its fitted marginal effect
falls from about 1.28 lakh/year at 1 year to 0.74 lakh/year at 7.7 years.
(The quadratic peaks at ~17 years, far outside the data -- I wouldn't
extrapolate it.) Log and square-root curves bend too much.

Slope uncertainty with only 25 points:

| method | SE | 95% interval |
|---|---:|---|
| classical t | 3,251 | 93,485 - 106,937 |
| HC3 | 3,447 | 93,081 - 107,342 |
| pairs bootstrap | 3,370 | 94,557 - 107,950 |
| residual bootstrap | 3,249 | 93,941 - 106,589 |

All four agree closely, consistent with the Breusch-Pagan result. The
uncertainty that matters here is the functional form, not the SE.

### 4.2 RQ2 -- extended data: slope is stable, controls add little

$$\widehat{\text{salary}} = 80{,}345 + 3{,}805 \times \text{experience}, \qquad R^2 = 0.824,\ \hat\sigma = 8{,}566$$

Diagnostics all pass: Shapiro-Wilk p = 0.79, Breusch-Pagan p = 0.28, RESET
p = 0.95, sorted DW = 1.98. HC3 and classical slope SEs differ by under 4%.

**Out-of-sample** (10 × repeated 10-fold CV):

| model | RMSE | MAE | out-of-fold R² |
|---|---:|---:|---:|
| mean only | 20,316 | 15,956 | 0 |
| linear | 8,543 | 6,862 | 0.816 |
| quadratic | 8,567 | 6,881 | 0.816 |

In-sample and CV R² are almost identical (0.824 vs 0.816), so there is no
overfitting to speak of.

**Sensitivity to controls** (HC3 SEs):

| specification | slope | SE | adj R² |
|---|---:|---:|---:|
| experience only | 3,805 | 81.6 | 0.824 |
| + age | 3,934 | 195.1 | 0.824 |
| + industry | 3,800 | 77.9 | 0.846 |
| + industry, education, location | 3,816 | 78.3 | 0.855 |
| + everything | 3,787 | 94.7 | 0.856 |
| all controls + age, **no** experience | -- | -- | 0.716 |

The slope barely moves (range 3,787 - 3,816 across the specifications
without age). The other columns are jointly significant (F = 4.77 on 29 df,
p = 8e-14) but add only ~3 points of adjusted R². Age is the exception: with
corr(age, experience) = 0.915 and VIF = 6.1 it soaks up the same variation,
the slope SE goes from 82 to 195, and nothing is gained. Dropping experience
altogether costs about 13 points of R² even with age and everything else in the
model.

**Slope by industry.** Separate regressions give slopes from 3,275
(Government, n = 48) to 4,071 (Tech, n = 165). A common-slope model with
industry intercepts vs. a full interaction model: F = 2.14 on 5 df,
p = 0.060. So there's weak evidence that Tech pays more per year of experience
than Government, but not enough to reject a common slope at 5%.

### 4.3 RQ3 -- coverage simulation

Setup: $\beta_0 = 80{,}000$, $\beta_1 = 3{,}800$, x drawn from an exponential
with mean 5 (capped at 30) to mimic the skewed experience column. Three error
models with roughly the same overall sd (~8.5k):

- normal: $\varepsilon \sim N(0, 8500^2)$
- heteroskedastic: $\varepsilon \sim N(0, (3000 + 1100x)^2)$
- heavy-tailed: scaled $t_3$

2,000 replications per cell, 999 bootstrap resamples. Monte Carlo SE ≈ 0.005.

**Slope CI coverage (target 0.95)**

| errors | n | classical | HC3 | pairs bootstrap |
|---|---:|---:|---:|---:|
| normal | 25 | 0.954 | 0.949 | 0.928 |
| normal | 100 | 0.947 | 0.942 | 0.936 |
| normal | 500 | 0.947 | 0.945 | 0.945 |
| heteroskedastic | 25 | **0.711** | 0.891 | 0.893 |
| heteroskedastic | 100 | **0.663** | 0.922 | 0.920 |
| heteroskedastic | 500 | **0.644** | 0.932 | 0.925 |
| heavy-tailed | 25 | 0.947 | 0.959 | 0.916 |
| heavy-tailed | 100 | 0.945 | 0.951 | 0.929 |
| heavy-tailed | 500 | 0.955 | 0.957 | 0.949 |

**PI coverage for one new person (target 0.95)**

| errors | n | at x = 1 | at x = 15 |
|---|---:|---:|---:|
| normal | 25 / 100 / 500 | 0.950 / 0.942 / 0.950 | 0.952 / 0.952 / 0.955 |
| heteroskedastic | 25 / 100 / 500 | 1.000 / 1.000 / 1.000 | **0.658 / 0.662 / 0.686** |
| heavy-tailed | 25 / 100 / 500 | 0.946 / 0.951 / 0.947 | 0.942 / 0.943 / 0.957 |

What stands out:

1. **Heteroskedasticity is the real problem, and it doesn't go away with n.**
   Classical coverage actually gets *worse* from n = 25 to 500. The classical
   SE is consistent for the wrong quantity: it averages the error variance
   over all points, while the slope is driven by high-leverage, high-x points,
   which here are also the noisiest. Skewed x makes this worse.
2. **Heavy tails alone are mostly harmless** for the slope CI -- the CLT does
   its job even at n = 25.
3. **HC3 is the best single choice.** It's never worse than ~0.94 when the
   classical interval is valid, and it recovers most of the lost coverage
   under heteroskedasticity. It still under-covers at n = 25 (0.89), which
   matches Long & Ervin (2000).
4. **The percentile pairs bootstrap is not better than HC3** and under-covers
   at small n even with normal errors (0.928 at n = 25).
5. **PIs can't be fixed by robust SEs.** The PI's width is dominated by
   $\hat\sigma$, a single number for all x. Under heteroskedasticity it's far
   too wide for juniors (100% coverage) and too narrow for seniors (~67%).
   Overall coverage still averages out near 95%, which is why this is easy to
   miss.

## 5. Practical takeaways

- Check RESET and a sorted Durbin-Watson even when R² is high -- on small
  datasets the curvature is where the error is.
- Report HC3 standard errors by default; when the data are homoskedastic
  (like the 500-row set) they cost almost nothing.
- Treat prediction intervals from a constant-variance model as average
  statements. If residual spread changes with x, model the variance or use
  something like conformalized quantile regression.
- More control variables are not automatically better: a near-duplicate
  predictor (age) only inflated the variance of the coefficient I cared about.

## 6. Limitations

- The only real dataset has 25 rows and a narrow experience range.
- The extended dataset is synthetic, so RQ2 shows the *procedure* rather
  than a fact about labour markets.
- The simulation covers one form of heteroskedasticity (sd linear in x) and
  one x distribution. Wild bootstrap and BCa intervals weren't tried.

## References

1. Kutner, M., Nachtsheim, C., Neter, J., Li, W. *Applied Linear Statistical Models*, 5th ed., McGraw-Hill, 2005.
2. MacKinnon, J. G., White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. *Journal of Econometrics*, 29(3), 305-325.
3. Long, J. S., Ervin, L. H. (2000). Using heteroscedasticity consistent standard errors in the linear regression model. *The American Statistician*, 54(3), 217-224.
4. Ramsey, J. B. (1969). Tests for specification errors in classical linear least-squares regression analysis. *JRSS Series B*, 31(2), 350-371.
5. Koenker, R. (1981). A note on studentizing a test for heteroscedasticity. *Journal of Econometrics*, 17(1), 107-112.
6. Davison, A. C., Hinkley, D. V. *Bootstrap Methods and their Application*. Cambridge University Press, 1997.
7. Romano, Y., Patterson, E., Candès, E. (2019). Conformalized quantile regression. *NeurIPS*.
