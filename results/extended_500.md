# Part 2 - extended dataset (n = 500)

```
OLS: salary ~ experience    n = 500

                      coef     std err        t     P>|t|      [0.025      0.975]
intercept        80344.786     550.574   145.93         0    79263.05    81426.52
experience        3804.889      78.741    48.32    4e-190     3650.18     3959.60

R^2 = 0.8242   adj R^2 = 0.8239
residual std error = 8566.18 on 498 df
F = 2334.95 (p = 3.96e-190)
```

## Assumption checks

| test                    |     stat |        p |
|:------------------------|---------:|---------:|
| Shapiro-Wilk            | 0.9979   |   0.794  |
| Jarque-Bera             | 0.3172   |   0.8533 |
| Durbin-Watson           | 1.982    | nan      |
| Breusch-Pagan (Koenker) | 1.173    |   0.2788 |
| RESET (power 2)         | 0.003862 |   0.9505 |

Slope SE: classical 78.7, HC3 81.6 (ratio 1.036).

## Repeated 10-fold cross-validation (10 repeats, 100 folds)

| model                |   RMSE |   RMSE sd |    MAE |   R2 (out of fold) |
|:---------------------|-------:|----------:|-------:|-------------------:|
| mean only (baseline) | 20,316 |     2,241 | 15,956 |              0     |
| linear               |  8,543 |       904 |  6,862 |              0.816 |
| quadratic            |  8,567 |       908 |  6,881 |              0.816 |

## Sensitivity of the experience slope to controls (HC3 SEs)

| specification                   |   slope |   HC3 SE |    R2 |   adj R2 |   params |
|:--------------------------------|--------:|---------:|------:|---------:|---------:|
| experience only                 |   3,805 |     81.6 | 0.824 |    0.824 |        2 |
| + age                           |   3,934 |    195.1 | 0.824 |    0.824 |        3 |
| + industry                      |   3,800 |     77.9 | 0.847 |    0.846 |        7 |
| + industry, education, location |   3,816 |     78.3 | 0.86  |    0.855 |       18 |
| + everything                    |   3,787 |     94.7 | 0.864 |    0.856 |       31 |
| no experience (controls + age)  |     nan |    nan   | 0.733 |    0.716 |       31 |

corr(experience, age) = 0.915, VIF = 6.11

Nested F-test, everything vs experience only: F = 4.77, df = 29, p = 8e-14

## Does the slope differ by industry?

| industry      |   n |   intercept |   slope |   lower |   upper |    R2 |
|:--------------|----:|------------:|--------:|--------:|--------:|------:|
| Government    |  48 |      78,395 |   3,275 |   2,626 |   3,925 | 0.691 |
| Healthcare    |  96 |      80,303 |   3,551 |   3,206 |   3,896 | 0.816 |
| Finance       |  97 |      82,435 |   3,640 |   3,327 |   3,953 | 0.849 |
| Manufacturing |  45 |      74,932 |   3,922 |   3,403 |   4,441 | 0.844 |
| Education     |  49 |      76,484 |   3,941 |   3,547 |   4,336 | 0.896 |
| Tech          | 165 |      82,619 |   4,071 |   3,822 |   4,321 | 0.864 |

Interaction F-test (separate slopes vs common slope + industry intercepts): F = 2.14, df = 5, p = 0.0597
