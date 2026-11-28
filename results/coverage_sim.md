# Part 3 - coverage simulation

2000 replications per cell, 999 bootstrap resamples, seed 2801. Monte Carlo SE of a coverage near 0.95 is about 0.005.

## Slope CI coverage (nominal 0.95)

| errors          |   n |   classical |   HC3 |   pairs bootstrap |
|:----------------|----:|------------:|------:|------------------:|
| normal          |  25 |       0.954 | 0.949 |             0.928 |
| normal          | 100 |       0.947 | 0.942 |             0.936 |
| normal          | 500 |       0.947 | 0.945 |             0.945 |
| heteroskedastic |  25 |       0.711 | 0.891 |             0.893 |
| heteroskedastic | 100 |       0.663 | 0.922 |             0.920 |
| heteroskedastic | 500 |       0.644 | 0.932 |             0.925 |
| heavy-tailed    |  25 |       0.947 | 0.959 |             0.916 |
| heavy-tailed    | 100 |       0.945 | 0.951 |             0.929 |
| heavy-tailed    | 500 |       0.955 | 0.957 |             0.949 |

## Prediction interval coverage for one new person (nominal 0.95)

| errors          |   n |   PI at x=1 |   PI at x=15 |
|:----------------|----:|------------:|-------------:|
| normal          |  25 |       0.950 |        0.952 |
| normal          | 100 |       0.942 |        0.952 |
| normal          | 500 |       0.950 |        0.955 |
| heteroskedastic |  25 |       1.000 |        0.658 |
| heteroskedastic | 100 |       1.000 |        0.662 |
| heteroskedastic | 500 |       1.000 |        0.686 |
| heavy-tailed    |  25 |       0.946 |        0.942 |
| heavy-tailed    | 100 |       0.951 |        0.943 |
| heavy-tailed    | 500 |       0.947 |        0.957 |
