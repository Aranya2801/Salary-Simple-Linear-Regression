"""Simple linear regression y = b0 + b1*x, fitted by ordinary least squares.

Everything here is written out by hand (no statsmodels / sklearn) so the
formulas are visible. tests/test_ols.py checks the numbers against
statsmodels to make sure I haven't messed anything up.
"""
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Interval:
    fit: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


class SimpleOLS:
    def __init__(self):
        self.fitted_ = False

    def fit(self, x, y):
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        if x.shape != y.shape:
            raise ValueError(f"x and y have different lengths ({len(x)} vs {len(y)})")
        if len(x) < 3:
            raise ValueError("need at least 3 points (n - 2 degrees of freedom)")
        if np.ptp(x) == 0:
            raise ValueError("x is constant, slope is not identifiable")

        n = len(x)
        xbar, ybar = x.mean(), y.mean()
        sxx = np.sum((x - xbar) ** 2)
        sxy = np.sum((x - xbar) * (y - ybar))

        self.slope = sxy / sxx
        self.intercept = ybar - self.slope * xbar

        fitted = self.intercept + self.slope * x
        resid = y - fitted

        self.n, self.df_resid = n, n - 2
        self.x, self.y = x, y
        self.xbar, self.sxx = xbar, sxx
        self.fittedvalues, self.resid = fitted, resid

        self.sse = np.sum(resid**2)
        self.sst = np.sum((y - ybar) ** 2)
        self.ssr = self.sst - self.sse
        self.sigma2 = self.sse / self.df_resid  # unbiased estimate of error variance
        self.sigma = np.sqrt(self.sigma2)

        self.se_slope = self.sigma / np.sqrt(sxx)
        self.se_intercept = self.sigma * np.sqrt(1 / n + xbar**2 / sxx)

        self.fitted_ = True
        return self

    # ---- basic outputs -------------------------------------------------

    def predict(self, x_new):
        self._check()
        return self.intercept + self.slope * np.asarray(x_new, dtype=float)

    @property
    def params(self):
        return np.array([self.intercept, self.slope])

    @property
    def bse(self):
        return np.array([self.se_intercept, self.se_slope])

    @property
    def tvalues(self):
        return self.params / self.bse

    @property
    def pvalues(self):
        return 2 * stats.t.sf(np.abs(self.tvalues), self.df_resid)

    @property
    def rsquared(self):
        return self.ssr / self.sst

    @property
    def rsquared_adj(self):
        return 1 - (1 - self.rsquared) * (self.n - 1) / self.df_resid

    @property
    def fvalue(self):
        # with one predictor F is just t^2 for the slope
        return self.ssr / self.sigma2

    @property
    def f_pvalue(self):
        return stats.f.sf(self.fvalue, 1, self.df_resid)

    def conf_int(self, alpha=0.05):
        t = stats.t.ppf(1 - alpha / 2, self.df_resid)
        return np.column_stack([self.params - t * self.bse, self.params + t * self.bse])

    # ---- intervals for new x ---------------------------------------------

    def _band(self, x_new, alpha, extra):
        self._check()
        x_new = np.atleast_1d(np.asarray(x_new, dtype=float))
        yhat = self.predict(x_new)
        t = stats.t.ppf(1 - alpha / 2, self.df_resid)
        se = self.sigma * np.sqrt(extra + 1 / self.n + (x_new - self.xbar) ** 2 / self.sxx)
        return Interval(yhat, yhat - t * se, yhat + t * se)

    def mean_interval(self, x_new, alpha=0.05):
        """CI for E[y | x] -- the regression line itself."""
        return self._band(x_new, alpha, extra=0.0)

    def prediction_interval(self, x_new, alpha=0.05):
        """PI for a single new person at x. Always wider than the CI."""
        return self._band(x_new, alpha, extra=1.0)

    # ---- robust SE ----------------------------------------------------------

    def hc_se(self, kind="HC3"):
        """Heteroskedasticity-consistent SEs (White / MacKinnon-White).

        Returns (se_intercept, se_slope).
        """
        self._check()
        X = np.column_stack([np.ones(self.n), self.x])
        XtX_inv = np.linalg.inv(X.T @ X)
        e2 = self.resid**2
        h = self.leverage()
        if kind == "HC0":
            w = e2
        elif kind == "HC1":
            w = e2 * self.n / self.df_resid
        elif kind == "HC3":
            w = e2 / (1 - h) ** 2
        else:
            raise ValueError(f"unknown kind {kind!r}")
        cov = XtX_inv @ (X.T * w) @ X @ XtX_inv
        return np.sqrt(np.diag(cov))

    # ---- influence --------------------------------------------------------

    def leverage(self):
        self._check()
        return 1 / self.n + (self.x - self.xbar) ** 2 / self.sxx

    def studentized_resid(self, external=True):
        """Internally or externally studentized residuals."""
        h = self.leverage()
        r = self.resid / (self.sigma * np.sqrt(1 - h))
        if not external:
            return r
        # leave-one-out sigma, closed form (no refitting needed)
        df = self.df_resid
        return r * np.sqrt((df - 1) / (df - r**2))

    def cooks_distance(self):
        h = self.leverage()
        r = self.studentized_resid(external=False)
        return r**2 / 2 * h / (1 - h)  # p = 2 parameters

    def loo_residuals(self):
        """Leave-one-out prediction errors e_i / (1 - h_i)."""
        return self.resid / (1 - self.leverage())

    def press_rmse(self):
        return np.sqrt(np.mean(self.loo_residuals() ** 2))

    # ---- printing -------------------------------------------------------

    def summary(self, alpha=0.05, xname="x", yname="y"):
        self._check()
        ci = self.conf_int(alpha)
        lines = [
            f"OLS: {yname} ~ {xname}    n = {self.n}",
            "",
            f"{'':12}{'coef':>14}{'std err':>12}{'t':>9}{'P>|t|':>10}"
            f"{'[' + str(alpha / 2):>12}{str(1 - alpha / 2) + ']':>12}",
        ]
        for name, b, se, t, p, (lo, hi) in zip(
            ["intercept", xname], self.params, self.bse, self.tvalues, self.pvalues, ci
        ):
            lines.append(f"{name:12}{b:14.3f}{se:12.3f}{t:9.2f}{p:10.2g}{lo:12.2f}{hi:12.2f}")
        lines += [
            "",
            f"R^2 = {self.rsquared:.4f}   adj R^2 = {self.rsquared_adj:.4f}",
            f"residual std error = {self.sigma:.2f} on {self.df_resid} df",
            f"F = {self.fvalue:.2f} (p = {self.f_pvalue:.3g})",
        ]
        return "\n".join(lines)

    def _check(self):
        if not self.fitted_:
            raise RuntimeError("call fit() first")
