import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence

from salreg import SimpleOLS
from salreg.data import load_extended, load_original


@pytest.fixture(scope="module", params=["original", "extended"])
def xy(request):
    df = load_original() if request.param == "original" else load_extended()
    return df["years_experience"].to_numpy(), df["salary"].to_numpy()


@pytest.fixture(scope="module")
def pair(xy):
    x, y = xy
    ours = SimpleOLS().fit(x, y)
    ref = sm.OLS(y, sm.add_constant(x)).fit()
    return ours, ref


def test_coefficients_match_statsmodels(pair):
    ours, ref = pair
    np.testing.assert_allclose(ours.params, ref.params, rtol=1e-10)
    np.testing.assert_allclose(ours.bse, ref.bse, rtol=1e-10)
    np.testing.assert_allclose(ours.pvalues, ref.pvalues, rtol=1e-6, atol=1e-300)


def test_fit_stats_match(pair):
    ours, ref = pair
    assert ours.rsquared == pytest.approx(ref.rsquared)
    assert ours.rsquared_adj == pytest.approx(ref.rsquared_adj)
    assert ours.fvalue == pytest.approx(ref.fvalue)
    np.testing.assert_allclose(ours.conf_int(), ref.conf_int(), rtol=1e-10)


def test_intervals_match(pair):
    ours, ref = pair
    xs = np.array([0.0, 3.5, 10.0])
    pred = ref.get_prediction(sm.add_constant(xs, has_constant="add")).summary_frame(alpha=0.05)
    ci = ours.mean_interval(xs)
    pi = ours.prediction_interval(xs)
    np.testing.assert_allclose(ci.lower, pred["mean_ci_lower"], rtol=1e-10)
    np.testing.assert_allclose(ci.upper, pred["mean_ci_upper"], rtol=1e-10)
    np.testing.assert_allclose(pi.lower, pred["obs_ci_lower"], rtol=1e-10)
    np.testing.assert_allclose(pi.upper, pred["obs_ci_upper"], rtol=1e-10)


def test_robust_se_match(pair):
    ours, ref = pair
    for kind in ["HC0", "HC1", "HC3"]:
        np.testing.assert_allclose(ours.hc_se(kind), ref.get_robustcov_results(kind).bse,
                                   rtol=1e-8)


def test_influence_match(pair):
    ours, ref = pair
    infl = OLSInfluence(ref)
    np.testing.assert_allclose(ours.leverage(), infl.hat_matrix_diag, rtol=1e-10)
    np.testing.assert_allclose(ours.studentized_resid(external=False),
                               infl.resid_studentized_internal, rtol=1e-8)
    np.testing.assert_allclose(ours.studentized_resid(), infl.resid_studentized_external,
                               rtol=1e-8)
    np.testing.assert_allclose(ours.cooks_distance(), infl.cooks_distance[0], rtol=1e-8)


def test_press_equals_loo_refit():
    # PRESS shortcut should give exactly what refitting n times gives
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, 30)
    y = 2 + 3 * x + rng.normal(0, 1, 30)
    m = SimpleOLS().fit(x, y)
    loo = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        loo.append(y[i] - SimpleOLS().fit(x[keep], y[keep]).predict(x[i]))
    np.testing.assert_allclose(m.loo_residuals(), loo, rtol=1e-10)


def test_pi_wider_than_ci(pair):
    ours, _ = pair
    xs = np.linspace(0, 20, 7)
    ci, pi = ours.mean_interval(xs), ours.prediction_interval(xs)
    assert np.all(pi.lower < ci.lower) and np.all(pi.upper > ci.upper)


def test_exact_line():
    x = np.arange(10.0)
    m = SimpleOLS().fit(x, 5 - 2 * x + 0 * x)
    assert m.slope == pytest.approx(-2)
    assert m.intercept == pytest.approx(5)


@pytest.mark.parametrize(
    "x, y",
    [
        ([1, 2], [1, 2]),  # too few points
        ([1, 1, 1, 1], [1, 2, 3, 4]),  # constant x
        ([1, 2, 3], [1, 2]),  # length mismatch
    ],
)
def test_bad_input(x, y):
    with pytest.raises(ValueError):
        SimpleOLS().fit(x, y)


def test_predict_before_fit():
    with pytest.raises(RuntimeError):
        SimpleOLS().predict([1.0])
