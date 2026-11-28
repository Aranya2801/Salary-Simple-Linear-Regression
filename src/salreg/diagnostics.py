"""Assumption checks for a fitted SimpleOLS model.

Each function returns a small dict so results can go straight into a table.
"""
import numpy as np
from scipy import stats

from .ols import SimpleOLS


def shapiro_wilk(model):
    w, p = stats.shapiro(model.resid)
    return {"test": "Shapiro-Wilk", "stat": w, "p": p}


def jarque_bera(model):
    res = stats.jarque_bera(model.resid)
    return {"test": "Jarque-Bera", "stat": res.statistic, "p": res.pvalue}


def durbin_watson(model, order_by=None):
    """DW statistic. For cross-sectional data the row order is arbitrary,
    so by default I sort by x. Then a low DW doesn't mean 'autocorrelation'
    in the time series sense -- it means neighbouring x values have
    residuals with the same sign, i.e. the line is missing some curvature.
    """
    key = model.x if order_by is None else np.asarray(order_by)
    e = model.resid[np.argsort(key, kind="stable")]
    dw = np.sum(np.diff(e) ** 2) / np.sum(e**2)
    return {"test": "Durbin-Watson", "stat": dw, "p": np.nan}


def breusch_pagan(model):
    """Koenker's studentized version: LM = n * R^2 from e^2 ~ x."""
    aux = SimpleOLS().fit(model.x, model.resid**2)
    lm = model.n * aux.rsquared
    return {"test": "Breusch-Pagan (Koenker)", "stat": lm, "p": stats.chi2.sf(lm, 1)}


def reset_test(model, power=2):
    """Ramsey RESET: add yhat^2 (.. yhat^power) and F-test them.

    A small p-value says a straight line isn't enough.
    """
    yhat = model.fittedvalues
    extra = [yhat**k for k in range(2, power + 1)]
    X = np.column_stack([np.ones(model.n), model.x] + extra)
    # scale columns, yhat^3 gets huge otherwise
    X = X / np.abs(X).max(axis=0)
    beta, *_ = np.linalg.lstsq(X, model.y, rcond=None)
    sse_full = np.sum((model.y - X @ beta) ** 2)
    q = len(extra)
    df2 = model.n - X.shape[1]
    F = ((model.sse - sse_full) / q) / (sse_full / df2)
    return {"test": f"RESET (power {power})", "stat": F, "p": stats.f.sf(F, q, df2)}


def run_all(model):
    return [
        shapiro_wilk(model),
        jarque_bera(model),
        durbin_watson(model),
        breusch_pagan(model),
        reset_test(model),
    ]


def influential_points(model, cooks_cut=None):
    """Indices with Cook's D above 4/n (the usual rule of thumb)."""
    cut = 4 / model.n if cooks_cut is None else cooks_cut
    d = model.cooks_distance()
    idx = np.where(d > cut)[0]
    return idx[np.argsort(-d[idx])]
