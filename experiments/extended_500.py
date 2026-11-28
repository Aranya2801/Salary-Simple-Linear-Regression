"""Part 2: the 500-row dataset.

Questions:
  - does simple regression hold up out of sample (repeated 10-fold CV)?
  - is the experience slope confounded? i.e. does it change once we control
    for industry, education, location, etc.?
  - is one slope enough, or does it differ by industry?

Run from the repo root:  python experiments/extended_500.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

from salreg import SimpleOLS
from salreg import diagnostics as dg
from salreg.data import load_extended
from salreg.plots import BLUE, GREY, RED, diagnostic_panel, fit_plot
from salreg.resampling import cross_validate

OUT = Path("results")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 2801

df = load_extended()
x, y = df["years_experience"].to_numpy(), df["salary"].to_numpy()
m = SimpleOLS().fit(x, y)
print(m.summary(xname="experience", yname="salary"))

report = ["# Part 2 - extended dataset (n = 500)\n"]
report.append("```\n" + m.summary(xname="experience", yname="salary") + "\n```\n")

diag = pd.DataFrame(dg.run_all(m))
print(diag)
report.append("## Assumption checks\n")
report.append(diag.to_markdown(index=False, floatfmt=".4g") + "\n")

hc3 = m.hc_se("HC3")
report.append(
    f"Slope SE: classical {m.se_slope:.1f}, HC3 {hc3[1]:.1f} "
    f"(ratio {hc3[1] / m.se_slope:.3f}).\n"
)

# ---- out-of-sample performance, 10 x repeated 10-fold CV


def mean_only(xt, yt, xs):
    return np.full(len(xs), yt.mean())


def linear(xt, yt, xs):
    return SimpleOLS().fit(xt, yt).predict(xs)


def quadratic(xt, yt, xs):
    return np.polyval(np.polyfit(xt, yt, 2), xs)


cv_rows = []
for name, f in [("mean only (baseline)", mean_only), ("linear", linear),
                ("quadratic", quadratic)]:
    r = cross_validate(x, y, f, k=10, repeats=10, rng=SEED)
    cv_rows.append({
        "model": name,
        "RMSE": r["rmse"].mean(), "RMSE sd": r["rmse"].std(ddof=1),
        "MAE": r["mae"].mean(), "R2 (out of fold)": r["r2"].mean(),
    })
cv = pd.DataFrame(cv_rows)
print(cv)
report.append("## Repeated 10-fold cross-validation (10 repeats, 100 folds)\n")
cv = cv.round({"RMSE": 0, "RMSE sd": 0, "MAE": 0, "R2 (out of fold)": 3})
report.append(cv.to_markdown(index=False, floatfmt=",g") + "\n")

# ---- does the slope survive adding controls?
specs = {
    "experience only": "salary ~ years_experience",
    "+ age": "salary ~ years_experience + age",
    "+ industry": "salary ~ years_experience + C(industry)",
    "+ industry, education, location": (
        "salary ~ years_experience + C(industry) + C(education) + C(location)"
    ),
    "+ everything": (
        "salary ~ years_experience + C(industry) + C(education) + C(location)"
        " + C(job_title) + C(gender) + skill_score + performance_rating"
    ),
    "no experience (controls + age)": (
        "salary ~ C(industry) + C(education) + C(location)"
        " + C(job_title) + C(gender) + skill_score + performance_rating + age"
    ),
}
ctrl_rows = []
fits = {}
for name, f in specs.items():
    r = smf.ols(f, data=df).fit(cov_type="HC3")
    fits[name] = r
    b = r.params.get("years_experience", np.nan)
    se = r.bse.get("years_experience", np.nan)
    ctrl_rows.append({"specification": name, "slope": b, "HC3 SE": se,
                      "R2": r.rsquared, "adj R2": r.rsquared_adj, "params": len(r.params)})
ctrl = pd.DataFrame(ctrl_rows)
print(ctrl)
report.append("## Sensitivity of the experience slope to controls (HC3 SEs)\n")
ctrl = ctrl.round({"slope": 0, "HC3 SE": 1, "R2": 3, "adj R2": 3})
report.append(ctrl.to_markdown(index=False, floatfmt=",g") + "\n")

# age and experience are almost the same variable
X = df[["years_experience", "age"]].assign(const=1.0).to_numpy()
vif = variance_inflation_factor(X, 0)
corr = np.corrcoef(df["years_experience"], df["age"])[0, 1]
report.append(f"corr(experience, age) = {corr:.3f}, VIF = {vif:.2f}\n")

# nested F test: do the extra columns add anything beyond experience?
base = smf.ols(specs["experience only"], data=df).fit()
full = smf.ols(specs["+ everything"], data=df).fit()
f_stat, f_p, df_diff = full.compare_f_test(base)
report.append(
    f"Nested F-test, everything vs experience only: F = {f_stat:.2f}, "
    f"df = {int(df_diff)}, p = {f_p:.3g}\n"
)

# ---- slope by industry
ind_rows = []
for ind, g in df.groupby("industry"):
    mi = SimpleOLS().fit(g["years_experience"], g["salary"])
    lo, hi = mi.conf_int()[1]
    ind_rows.append({"industry": ind, "n": mi.n, "intercept": mi.intercept,
                     "slope": mi.slope, "lower": lo, "upper": hi, "R2": mi.rsquared})
ind = pd.DataFrame(ind_rows).sort_values("slope")
print(ind)

common = smf.ols("salary ~ years_experience + C(industry)", data=df).fit()
inter = smf.ols("salary ~ years_experience * C(industry)", data=df).fit()
fi, pi_, dfi = inter.compare_f_test(common)
report.append("## Does the slope differ by industry?\n")
report.append(ind.round({"intercept": 0, "slope": 0, "lower": 0, "upper": 0, "R2": 3})
              .to_markdown(index=False, floatfmt=",g") + "\n")
report.append(
    f"Interaction F-test (separate slopes vs common slope + industry intercepts): "
    f"F = {fi:.2f}, df = {int(dfi)}, p = {pi_:.3g}\n"
)

# ---- figures
fig, ax = plt.subplots(figsize=(7, 4.5))
fit_plot(m, ax, ylabel="Salary (USD)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
ax.set_title("Salary vs experience, n = 500")
fig.savefig(FIG / "ext_fit.png")

fig = diagnostic_panel(m, title="Residual diagnostics, extended data (n = 500)")
fig.savefig(FIG / "ext_diagnostics.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
c = ctrl.dropna(subset=["slope"])
yy = np.arange(len(c))
ax.errorbar(c["slope"], yy, xerr=1.96 * c["HC3 SE"], fmt="o", color=BLUE, capsize=3)
ax.axvline(m.slope, color=GREY, ls="--", lw=1)
ax.set_yticks(yy, c["specification"])
ax.invert_yaxis()
ax.set(xlabel="experience slope (USD / year), 95% CI", title="Slope under different controls")
ax = axes[1]
yy = np.arange(len(ind))
ax.errorbar(ind["slope"], yy, xerr=[ind["slope"] - ind["lower"], ind["upper"] - ind["slope"]],
            fmt="o", color=RED, capsize=3)
ax.axvline(m.slope, color=GREY, ls="--", lw=1)
ax.set_yticks(yy, [f"{a} (n={b})" for a, b in zip(ind["industry"], ind["n"])])
ax.set(xlabel="experience slope (USD / year), 95% CI", title="Slope by industry")
fig.tight_layout()
fig.savefig(FIG / "ext_slope_stability.png")

(OUT / "extended_500.md").write_text("\n".join(report))
print("written results/extended_500.md")
