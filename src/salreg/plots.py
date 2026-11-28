import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    }
)

BLUE = "#1f4e79"
GREY = "#6b6b6b"
RED = "#b03a2e"


def _short_num(v, _):
    return f"{v / 1e3:,.0f}k" if abs(v) >= 1e3 else f"{v:g}"


def fit_plot(model, ax=None, xlabel="Years of experience", ylabel="Salary", alpha=0.05):
    ax = ax or plt.gca()
    grid = np.linspace(model.x.min(), model.x.max(), 200)
    ci = model.mean_interval(grid, alpha)
    pi = model.prediction_interval(grid, alpha)
    level = int(round(100 * (1 - alpha)))
    ax.fill_between(grid, pi.lower, pi.upper, color=BLUE, alpha=0.10, lw=0,
                    label=f"{level}% prediction interval")
    ax.fill_between(grid, ci.lower, ci.upper, color=BLUE, alpha=0.30, lw=0,
                    label=f"{level}% CI for the mean")
    ax.scatter(model.x, model.y, s=14, color=GREY, alpha=0.7, label="data")
    ax.plot(grid, ci.fit, color=BLUE, lw=2,
            label=f"y = {model.intercept:,.0f} + {model.slope:,.0f} x")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    return ax


def diagnostic_panel(model, title=None):
    """The usual 2x2 residual plots (same layout as R's plot.lm)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fitted, resid = model.fittedvalues, model.resid
    r_int = model.studentized_resid(external=False)
    frac = 0.6 if model.n < 50 else 0.3

    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=12, color=GREY, alpha=0.7)
    sm = lowess(resid, fitted, frac=frac)
    ax.plot(sm[:, 0], sm[:, 1], color=RED, lw=1.5)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set(xlabel="Fitted values", ylabel="Residuals", title="Residuals vs fitted")

    ax = axes[0, 1]
    (osm, osr), (slope, icpt, _) = stats.probplot(r_int, dist="norm")
    ax.scatter(osm, osr, s=12, color=GREY, alpha=0.7)
    ax.plot(osm, slope * osm + icpt, color=RED, lw=1.2)
    ax.set(xlabel="Theoretical quantiles", ylabel="Standardized residuals", title="Normal Q-Q")

    ax = axes[1, 0]
    s = np.sqrt(np.abs(r_int))
    ax.scatter(fitted, s, s=12, color=GREY, alpha=0.7)
    sm = lowess(s, fitted, frac=frac)
    ax.plot(sm[:, 0], sm[:, 1], color=RED, lw=1.5)
    ax.set(xlabel="Fitted values", ylabel=r"$\sqrt{|\mathrm{std.\ residual}|}$",
           title="Scale-location")

    ax = axes[1, 1]
    h = model.leverage()
    ax.scatter(h, r_int, s=12, color=GREY, alpha=0.7)
    # Cook's distance contours at 0.5 and 1
    hh = np.linspace(h.min(), h.max() * 1.05, 100)
    for d in (0.5, 1.0):
        r = np.sqrt(2 * d * (1 - hh) / hh)
        ax.plot(hh, r, color=RED, ls=":", lw=1)
        ax.plot(hh, -r, color=RED, ls=":", lw=1)
    ax.set_ylim(min(r_int.min(), -3) * 1.1, max(r_int.max(), 3) * 1.1)
    # label the 3 most influential points
    cd = model.cooks_distance()
    for i in np.argsort(-cd)[:3]:
        ax.annotate(str(i), (h[i], r_int[i]), fontsize=8, xytext=(3, 3),
                    textcoords="offset points")
    ax.set(xlabel="Leverage", ylabel="Standardized residuals",
           title="Residuals vs leverage (dotted: Cook's D = 0.5, 1)")

    for ax in (axes[0, 0], axes[1, 0]):
        ax.xaxis.set_major_formatter(plt.FuncFormatter(_short_num))
    axes[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(_short_num))
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
