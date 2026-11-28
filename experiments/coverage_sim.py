"""Part 3: do the 95% intervals actually cover 95% of the time?

Monte Carlo study. Data are generated to look like the 500-row dataset
(intercept 80k, slope 3.8k/yr, skewed experience distribution, residual
sd around 8.5k), then I break the textbook assumptions one at a time:

  normal          - iid normal errors (everything should work)
  heteroskedastic - error sd grows with experience
  heavy-tailed    - t(3) errors, same overall sd

For each setting and sample size I check
  - slope CI coverage: classical t, HC3, pairs-bootstrap percentile
  - prediction interval coverage for a new person at 1 and at 15 years

Run from the repo root:  python experiments/coverage_sim.py [--reps 2000]
Takes a minute or two with the defaults.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from salreg import SimpleOLS
from salreg.plots import BLUE, GREY, RED
from salreg.resampling import pairs_bootstrap, percentile_ci

B0, B1, SD = 80_000, 3_800, 8_500
X_NEW = np.array([1.0, 15.0])


def draw_x(n, rng):
    # roughly matches the experience column: right skewed, mean ~5, max ~25
    return np.minimum(rng.exponential(5.0, n), 30.0)


def draw_err(x, kind, rng):
    if kind == "normal":
        return rng.normal(0, SD, x.shape)
    if kind == "heteroskedastic":
        # sd = 3k at x=0, about 8.5k at x=5, ~20k at x=15
        return rng.normal(0, 3_000 + 1_100 * x, x.shape)
    if kind == "heavy-tailed":
        df = 3
        return rng.standard_t(df, x.shape) * SD / np.sqrt(df / (df - 2))
    raise ValueError(kind)


def one_rep(n, kind, rng, n_boot):
    x = draw_x(n, rng)
    y = B0 + B1 * x + draw_err(x, kind, rng)
    m = SimpleOLS().fit(x, y)
    tq = stats.t.ppf(0.975, m.df_resid)

    lo, hi = m.conf_int()[1]
    se3 = m.hc_se("HC3")[1]
    blo, bhi = percentile_ci(pairs_bootstrap(x, y, n_boot=n_boot, rng=rng)[1])

    pi = m.prediction_interval(X_NEW)
    y_new = B0 + B1 * X_NEW + draw_err(X_NEW, kind, rng)
    pi_hit = (pi.lower <= y_new) & (y_new <= pi.upper)

    return {
        "classical": (lo <= B1 <= hi, hi - lo),
        "HC3": (abs(m.slope - B1) <= tq * se3, 2 * tq * se3),
        "pairs bootstrap": (blo <= B1 <= bhi, bhi - blo),
        "pi_hit": pi_hit,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--boot", type=int, default=999)
    ap.add_argument("--seed", type=int, default=2801)
    args = ap.parse_args()

    out = Path("results")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows = []
    for kind in ["normal", "heteroskedastic", "heavy-tailed"]:
        for n in [25, 100, 500]:
            hits = {k: [] for k in ["classical", "HC3", "pairs bootstrap"]}
            widths = {k: [] for k in hits}
            pi_hits = []
            for _ in range(args.reps):
                r = one_rep(n, kind, rng, args.boot)
                for k in hits:
                    hits[k].append(r[k][0])
                    widths[k].append(r[k][1])
                pi_hits.append(r["pi_hit"])
            pi_hits = np.array(pi_hits)
            for k in hits:
                rows.append({"errors": kind, "n": n, "method": k,
                             "coverage": np.mean(hits[k]),
                             "median width": np.median(widths[k])})
            rows.append({"errors": kind, "n": n, "method": "PI at x=1",
                         "coverage": pi_hits[:, 0].mean(), "median width": np.nan})
            rows.append({"errors": kind, "n": n, "method": "PI at x=15",
                         "coverage": pi_hits[:, 1].mean(), "median width": np.nan})
            print(kind, n, {k: round(np.mean(v), 3) for k, v in hits.items()},
                  pi_hits.mean(axis=0).round(3))

    res = pd.DataFrame(rows)
    res.to_csv(out / "coverage_sim.csv", index=False)

    mc_se = np.sqrt(0.95 * 0.05 / args.reps)
    slope = res[~res["method"].str.startswith("PI")]
    pis = res[res["method"].str.startswith("PI")]
    wide = slope.pivot_table(index=["errors", "n"], columns="method", values="coverage",
                             sort=False)
    pi_wide = pis.pivot_table(index=["errors", "n"], columns="method", values="coverage",
                              sort=False)
    md = [
        "# Part 3 - coverage simulation\n",
        f"{args.reps} replications per cell, {args.boot} bootstrap resamples, seed {args.seed}. "
        f"Monte Carlo SE of a coverage near 0.95 is about {mc_se:.3f}.\n",
        "## Slope CI coverage (nominal 0.95)\n",
        wide.reset_index().to_markdown(index=False, floatfmt=".3f") + "\n",
        "## Prediction interval coverage for one new person (nominal 0.95)\n",
        pi_wide.reset_index().to_markdown(index=False, floatfmt=".3f") + "\n",
    ]
    (out / "coverage_sim.md").write_text("\n".join(md))

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    colors = {"classical": GREY, "HC3": BLUE, "pairs bootstrap": RED}
    for ax, kind in zip(axes, ["normal", "heteroskedastic", "heavy-tailed"]):
        sub = slope[slope["errors"] == kind]
        for j, (meth, g) in enumerate(sub.groupby("method", sort=False)):
            xs = np.arange(len(g)) + (j - 1) * 0.22
            ax.bar(xs, g["coverage"], width=0.22, color=colors[meth], label=meth)
        ax.axhline(0.95, color="k", lw=1, ls="--")
        ax.axhspan(0.95 - 2 * mc_se, 0.95 + 2 * mc_se, color="k", alpha=0.08, lw=0)
        ax.set_xticks(range(3), [f"n={n}" for n in [25, 100, 500]])
        ax.set_ylim(0.6, 1.0)
        ax.set_title(f"{kind} errors")
    axes[0].set_ylabel("coverage of 95% slope CI")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(out / "figures" / "coverage_slope.png")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels, vals_lo, vals_hi = [], [], []
    for (kind, n), g in pi_wide.iterrows():
        short = {"normal": "normal", "heteroskedastic": "hetero", "heavy-tailed": "t(3)"}
        labels.append(f"{short[kind]}\nn={n}")
        vals_lo.append(g["PI at x=1"])
        vals_hi.append(g["PI at x=15"])
    xs = np.arange(len(labels))
    ax.bar(xs - 0.2, vals_lo, width=0.4, color=BLUE, label="new person at 1 yr")
    ax.bar(xs + 0.2, vals_hi, width=0.4, color=RED, label="new person at 15 yrs")
    ax.axhline(0.95, color="k", lw=1, ls="--")
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("coverage of 95% PI")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    ax.set_title("Prediction intervals are only right on average")
    fig.tight_layout()
    fig.savefig(out / "figures" / "coverage_pi.png")
    print("written results/coverage_sim.md")


if __name__ == "__main__":
    main()
