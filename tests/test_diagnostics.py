import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.stattools import durbin_watson as sm_dw

from salreg import SimpleOLS
from salreg import diagnostics as dg
from salreg.resampling import cross_validate, pairs_bootstrap, residual_bootstrap


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    x = np.sort(rng.uniform(0, 10, 80))
    y = 1 + 0.5 * x + rng.normal(0, 1 + 0.3 * x)  # deliberately heteroskedastic
    return x, y


def test_breusch_pagan(data):
    x, y = data
    m = SimpleOLS().fit(x, y)
    ref = sm.OLS(y, sm.add_constant(x)).fit()
    lm, p, *_ = het_breuschpagan(ref.resid, ref.model.exog)
    out = dg.breusch_pagan(m)
    assert out["stat"] == pytest.approx(lm)
    assert out["p"] == pytest.approx(p)
    assert out["p"] < 0.05  # should catch the heteroskedasticity


def test_reset(data):
    x, y = data
    m = SimpleOLS().fit(x, y)
    ref = sm.OLS(y, sm.add_constant(x)).fit()
    r = linear_reset(ref, power=2, use_f=True)
    out = dg.reset_test(m)
    assert out["stat"] == pytest.approx(r.fvalue, rel=1e-6)
    assert out["p"] == pytest.approx(r.pvalue, rel=1e-6)


def test_reset_detects_curvature():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 100)
    y = 10 * np.sqrt(x) + rng.normal(0, 0.5, 100)
    assert dg.reset_test(SimpleOLS().fit(x, y))["p"] < 1e-6


def test_durbin_watson(data):
    x, y = data  # already sorted by x
    m = SimpleOLS().fit(x, y)
    assert dg.durbin_watson(m)["stat"] == pytest.approx(sm_dw(m.resid))


def test_bootstrap_close_to_analytic():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 200)
    y = 4 + 2 * x + rng.normal(0, 2, 200)
    m = SimpleOLS().fit(x, y)
    _, b1 = pairs_bootstrap(x, y, n_boot=4000, rng=1)
    _, r1 = residual_bootstrap(x, y, n_boot=4000, rng=1)
    # homoskedastic data -> both bootstrap SEs should be near the textbook one
    assert np.std(b1) == pytest.approx(m.se_slope, rel=0.1)
    assert np.std(r1) == pytest.approx(m.se_slope, rel=0.1)


def test_cross_validate_shapes():
    x = np.arange(50.0)
    y = 3 * x + 1

    def fp(xt, yt, xs):
        return SimpleOLS().fit(xt, yt).predict(xs)

    res = cross_validate(x, y, fp, k=5, repeats=2, rng=0)
    assert len(res["rmse"]) == 10
    np.testing.assert_allclose(res["rmse"], 0, atol=1e-8)
