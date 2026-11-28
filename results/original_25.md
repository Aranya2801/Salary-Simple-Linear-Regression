# Part 1 - original dataset (n = 25)

```
OLS: salary ~ experience    n = 25

                      coef     std err        t     P>|t|      [0.025      0.975]
intercept       222624.848   15958.141    13.95     1e-12   189612.92   255636.78
experience      100211.437    3251.405    30.82   3.3e-20    93485.39   106937.48

R^2 = 0.9764   adj R^2 = 0.9753
residual std error = 32735.31 on 23 df
F = 949.93 (p = 3.3e-20)
```

## Assumption checks

| test                    |   stat |         p |
|:------------------------|-------:|----------:|
| Shapiro-Wilk            | 0.957  |   0.3585  |
| Jarque-Bera             | 0.7285 |   0.6947  |
| Durbin-Watson           | 1.102  | nan       |
| Breusch-Pagan (Koenker) | 0.5246 |   0.4689  |
| RESET (power 2)         | 6.807  |   0.01602 |

## Functional form (leave-one-out)

| model     |   params |     R2 |   AIC |   LOO RMSE |
|:----------|---------:|-------:|------:|-----------:|
| quadratic |        3 | 0.9819 | 519   |     31,971 |
| linear    |        2 | 0.9764 | 523.7 |     34,148 |
| sqrt(x)   |        2 | 0.9725 | 527.5 |     38,072 |
| log(x)    |        2 | 0.9238 | 553   |     66,015 |

## Slope uncertainty

| method             |    SE |   lower 95% |   upper 95% |
|:-------------------|------:|------------:|------------:|
| classical t        | 3,251 |      93,485 |     106,937 |
| HC3 robust         | 3,447 |      93,081 |     107,342 |
| pairs bootstrap    | 3,370 |      94,557 |     107,950 |
| residual bootstrap | 3,249 |      93,941 |     106,589 |

## Most influential rows (Cook's D)

|   row |   experience |   salary |   leverage |   stud_resid |   cooks_d |   slope_without |
|------:|-------------:|---------:|-----------:|-------------:|----------:|----------------:|
|    24 |          7.7 |  951,010 |      0.143 |        -1.46 |     0.169 |         101,815 |
|    23 |          7.5 |  931,910 |      0.13  |        -1.42 |     0.144 |         101,662 |
|    22 |          7.3 |  910,000 |      0.119 |        -1.47 |     0.139 |         101,608 |
|     2 |          1.6 |  340,000 |      0.122 |        -1.43 |     0.136 |          98,824 |
|     4 |          2.3 |  405,000 |      0.087 |        -1.59 |     0.112 |          99,081 |
