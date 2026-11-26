"""Baseline econometrics: does leveraged-ETF rebalancing demand move late-day prices, and does it reverse?

All regressions are OLS with Newey-West (HAC, 5 lags) standard errors. Returns in bp.
intensity_1530 = estimated rebalancing demand at 15:30 as % of the typical day's $ turnover in
semiconductor stocks. Because intensity = lev_share x return-so-far, including r_to1530 alongside
it separates the leveraged-ETF channel from generic intraday momentum.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("data/processed/intraday_dataset.csv", index_col=0, parse_dates=True)
df["period"] = pd.cut(df.index.year, [2015, 2019, 2021, 2026], labels=["2016-19", "2020-21", "2022-26"])
df["y_late_signed"] = df.y_late * np.sign(df.r_to1530)
df["y_rev_signed"] = df.y_rev * np.sign(df.r_to1530)
# semis-specific late return: strip out the market's late move
beta = smf.ols("y_late ~ spy_y_late", df).fit().params["spy_y_late"]
df["y_late_excess"] = df.y_late - beta * df.spy_y_late


def fit(formula, data):
    return smf.ols(formula, data.dropna(subset=[formula.split("~")[0].strip()])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5})


def row(name, res, keys):
    out = {"model": name, "n": int(res.nobs), "R2 %": round(100 * res.rsquared, 2)}
    for k in keys:
        if k in res.params:
            out[k] = f"{res.params[k]:+.3f} ({res.tvalues[k]:+.1f})"
    return out


K = ["r_first30", "r_to1530", "intensity_1530", "r_1500_1530", "pullback", "y_late"]
rows = []
rows.append(row("A1 Gao: y_late ~ r_first30", fit("y_late ~ r_first30", df), K))
rows.append(row("A2 y_late ~ r_to1530", fit("y_late ~ r_to1530", df), K))
rows.append(row("A3 + intensity", fit("y_late ~ r_to1530 + intensity_1530", df), K))
rows.append(row("A4 + pullback, controls", fit(
    "y_late ~ r_to1530 + intensity_1530 + r_1500_1530 + pullback + rv_1530 + vix_prev + opex", df), K))
for p in ["2016-19", "2020-21", "2022-26"]:
    rows.append(row(f"A3 {p}", fit("y_late ~ r_to1530 + intensity_1530", df[df.period == p]), K))
rows.append(row("A5 semis-excess late ret", fit("y_late_excess ~ r_to1530 + intensity_1530", df), K))
rows.append(row("P1 SPY placebo", fit("spy_y_late ~ spy_r_to1530 + intensity_1530", df), K + ["spy_r_to1530"]))
rows.append(row("B1 overnight ~", fit("y_overnight ~ r_to1530 + intensity_1530 + y_late", df), K))
rows.append(row("B2 close->next 10:00", fit("y_rev ~ r_to1530 + intensity_1530 + y_late", df), K))
for p in ["2016-19", "2020-21", "2022-26"]:
    rows.append(row(f"B2 {p}", fit("y_rev ~ r_to1530 + intensity_1530 + y_late", df[df.period == p]), K))
tab = pd.DataFrame(rows).set_index("model").fillna("")
pd.set_option("display.width", 250)
print("coef (t-stat), Newey-West 5 lags; returns in bp, intensity in % of daily semis turnover\n")
print(tab.to_string())

# Intuition table: sign-aligned late and reversal returns by |intensity| bucket (2016-2026)
df["int_bucket"] = pd.qcut(df.intensity_1530.abs(), 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"])
g = df.groupby("int_bucket", observed=True).agg(
    n=("y_late", "size"), abs_intensity=("intensity_1530", lambda s: s.abs().mean()),
    abs_r_to1530=("r_to1530", lambda s: s.abs().mean()),
    late_with_move_bp=("y_late_signed", "mean"), late_tstat=("y_late_signed", lambda s: s.mean() / s.std() * np.sqrt(len(s))),
    rev_with_move_bp=("y_rev_signed", "mean"), rev_tstat=("y_rev_signed", lambda s: s.mean() / s.std() * np.sqrt(len(s))))
print("\nSign-aligned returns by intensity quintile (positive late = continues with day's move; negative rev = snapback)\n")
print(g.round(2).to_string())
tab.to_csv("results/baseline_regressions.csv"); g.to_csv("results/intensity_buckets.csv")
