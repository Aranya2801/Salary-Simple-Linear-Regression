"""Bootstrap and cross-validation helpers.

The bootstrap is vectorised: for simple regression the slope has a closed
form, so B resamples can be done with a few array ops instead of B fits.
That matters for the coverage simulation, which runs thousands of these.
"""
import numpy as np

from .ols import SimpleOLS


def _slopes(x, y):
    """Row-wise OLS slope/intercept for 2-D arrays x, y of shape (B, n)."""
    xm = x.mean(axis=1, keepdims=True)
    ym = y.mean(axis=1, keepdims=True)
    sxx = np.sum((x - xm) ** 2, axis=1)
    sxy = np.sum((x - xm) * (y - ym), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = sxy / sxx
    b0 = ym.ravel() - b1 * xm.ravel()
    return b0, b1


def pairs_bootstrap(x, y, n_boot=2000, rng=None):
    """Resample (x_i, y_i) pairs. Doesn't assume constant variance."""
    rng = np.random.default_rng(rng)
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    b0, b1 = _slopes(x[idx], y[idx])
    ok = np.isfinite(b1)  # a resample with all-equal x is possible for tiny n
    return b0[ok], b1[ok]


def residual_bootstrap(x, y, n_boot=2000, rng=None):
    """Keep x fixed, resample residuals. Assumes homoskedastic errors."""
    rng = np.random.default_rng(rng)
    m = SimpleOLS().fit(x, y)
    # rescale residuals so their variance matches sigma^2 (Davison & Hinkley 6.2)
    r = m.resid / np.sqrt(1 - m.leverage())
    r = r - r.mean()
    e_star = rng.choice(r, size=(n_boot, m.n), replace=True)
    y_star = m.fittedvalues + e_star
    x_star = np.broadcast_to(m.x, y_star.shape)
    return _slopes(x_star, y_star)


def percentile_ci(draws, alpha=0.05):
    return np.quantile(draws, [alpha / 2, 1 - alpha / 2])


def kfold_indices(n, k, rng=None):
    rng = np.random.default_rng(rng)
    perm = rng.permutation(n)
    return np.array_split(perm, k)


def cross_validate(x, y, fit_predict, k=10, repeats=1, rng=None):
    """Repeated k-fold CV.

    fit_predict(x_train, y_train, x_test) -> y_pred. Returns a dict of
    arrays (one value per fold) for rmse, mae and r2 (out-of-fold R^2 using
    the training mean as the baseline).
    """
    rng = np.random.default_rng(rng)
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = {"rmse": [], "mae": [], "r2": []}
    for _ in range(repeats):
        for test in kfold_indices(len(x), k, rng):
            train = np.setdiff1d(np.arange(len(x)), test)
            pred = fit_predict(x[train], y[train], x[test])
            err = y[test] - pred
            out["rmse"].append(np.sqrt(np.mean(err**2)))
            out["mae"].append(np.mean(np.abs(err)))
            base = y[test] - y[train].mean()
            out["r2"].append(1 - np.sum(err**2) / np.sum(base**2))
    return {key: np.array(v) for key, v in out.items()}
