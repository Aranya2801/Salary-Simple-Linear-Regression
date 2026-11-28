"""Part 1: the original 25-row dataset.

Questions:
  - how good is the straight line, really?
  - is the relationship linear, or does salary growth slow down?
  - with only 25 points, how much do individual rows move the slope?

Run from the repo root:  python experiments/original_25.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from salreg import SimpleOLS
from salreg import diagnostics as dg
from salreg.data import load_original
from salreg.plots import BLUE, RED, diagnostic_panel, fit_plot
from salreg.resampling import pairs_bootstrap, percentile_ci, residual_bootstrap

OUT = Path("results")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 2801

df = load_original()
x, y = df["years_experience"].to_numpy(), df["salary"].to_numpy()
lin = SimpleOLS().fit(x, y)
print(lin.summary(xname="experience", yname="salary"))

report = ["# Part 1 - original dataset (n = 25)\n"]
report.append("```\n" + lin.summary(xname="experience", yname="salary") + "\n```\n")

# ---- assumption checks
diag = pd.DataFrame(dg.run_all(lin))
print(diag)
report.append("## Assumption checks\n")
report.append(diag.to_markdown(index=False, floatfmt=".4g") + "\n")

# ---- linear vs a few curved alternatives, compared by leave-one-out RMSE
# (n=25 is too small for a train/test split, LOO uses every point)


def loo_rmse(design):
    X = design(x)
    errs = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        errs.append(y[i] - X[i] @ beta)
    return np.sqrt(np.mean(np.square(errs)))


def fit_full(design):
    X = design(x)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    k = X.shape[1]
    n = len(y)
    sse = resid @ resid
    aic = n * np.log(sse / n) + 2 * (k + 1)
    r2 = 1 - sse / np.sum((y - y.mean()) ** 2)
    return beta, r2, aic


candidates = {
    "linear": lambda t: np.column_stack([np.ones_like(t), t]),
    "quadratic": lambda t: np.column_stack([np.ones_like(t), t, t**2]),
    "log(x)": lambda t: np.column_stack([np.ones_like(t), np.log(t)]),
    "sqrt(x)": lambda t: np.column_stack([np.ones_like(t), np.sqrt(t)]),
}
rows = []
for name, design in candidates.items():
    beta, r2, aic = fit_full(design)
    rows.append({"model": name, "params": design(x).shape[1], "R2": r2, "AIC": aic,
                 "LOO RMSE": loo_rmse(design)})
cmp = pd.DataFrame(rows).sort_values("LOO RMSE")
print(cmp)
report.append("## Functional form (leave-one-out)\n")
report.append(cmp.round({"R2": 4, "AIC": 1, "LOO RMSE": 0})
              .to_markdown(index=False, floatfmt=",g") + "\n")

# ---- uncertainty in the slope: t-interval vs HC3 vs bootstrap
_, b_pairs = pairs_bootstrap(x, y, n_boot=10_000, rng=SEED)
_, b_resid = residual_bootstrap(x, y, n_boot=10_000, rng=SEED)
t_ci = lin.conf_int()[1]
hc3 = lin.hc_se("HC3")[1]
tq = stats.t.ppf(0.975, lin.df_resid)
ci_tab = pd.DataFrame(
    [
        ["classical t", lin.se_slope, *t_ci],
        ["HC3 robust", hc3, lin.slope - tq * hc3, lin.slope + tq * hc3],
        ["pairs bootstrap", b_pairs.std(ddof=1), *percentile_ci(b_pairs)],
        ["residual bootstrap", b_resid.std(ddof=1), *percentile_ci(b_resid)],
    ],
    columns=["method", "SE", "lower 95%", "upper 95%"],
)
print(ci_tab)
report.append("## Slope uncertainty\n")
report.append(ci_tab.to_markdown(index=False, floatfmt=",.0f") + "\n")

# ---- influence
cd = lin.cooks_distance()
infl = pd.DataFrame({
    "row": np.arange(len(x)), "experience": x, "salary": y,
    "leverage": lin.leverage(), "stud_resid": lin.studentized_resid(), "cooks_d": cd,
})
top = infl.sort_values("cooks_d", ascending=False).head(5)
# how much does the slope move when each of these rows is dropped?
top["slope_without"] = [
    SimpleOLS().fit(np.delete(x, i), np.delete(y, i)).slope for i in top["row"]
]
print(top)
report.append("## Most influential rows (Cook's D)\n")
top = top.round({"leverage": 3, "stud_resid": 2, "cooks_d": 3, "slope_without": 0})
report.append(top.to_markdown(index=False, floatfmt=",g") + "\n")

# ---- figures
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fit_plot(lin, axes[0], ylabel="Salary")
axes[0].set_title("Straight-line fit with 95% bands")
grid = np.linspace(x.min(), x.max(), 200)
for name, color, ls in [("linear", BLUE, "-"), ("quadratic", RED, "--"), ("log(x)", "k", ":")]:
    beta, *_ = fit_full(candidates[name])
    axes[1].plot(grid, candidates[name](grid) @ beta, color=color, ls=ls, lw=2, label=name)
axes[1].scatter(x, y, s=18, color="0.4", zorder=3)
axes[1].set(xlabel="Years of experience", ylabel="Salary", title="Linear vs curved fits")
axes[1].legend(frameon=False)
for ax in axes:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e5:.0f}L"))
fig.tight_layout()
fig.savefig(FIG / "orig_fit.png")

fig = diagnostic_panel(lin, title="Residual diagnostics, original data (n = 25)")
fig.savefig(FIG / "orig_diagnostics.png")

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.hist(b_pairs, bins=60, color=BLUE, alpha=0.6, density=True, label="pairs bootstrap")
ax.hist(b_resid, bins=60, color=RED, alpha=0.4, density=True, label="residual bootstrap")
ax.axvline(lin.slope, color="k", lw=1)
ax.set(xlabel="slope (salary per year of experience)", ylabel="density",
       title="Bootstrap distribution of the slope (B = 10,000)")
ax.legend(frameon=False)
fig.savefig(FIG / "orig_bootstrap.png")

(OUT / "original_25.md").write_text("\n".join(report))
print("written results/original_25.md")
