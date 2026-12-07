"""Robustness checks for the market-neutral snapback result (SOXX vs SPY, close -> next 10:00).

1. IC by year, LightGBM with vs without leveraged-ETF features, and a block bootstrap of the difference.
2. Placebo: break the link between leveraged-ETF size and the day (block-shuffle lev_share in 20-day
   blocks, recompute the intensities from the true intraday returns), re-run the full walk-forward,
   and compare the IC of the real model with the placebo distribution.
3. Trade only high-flow days to reduce the cost drag; cost grid on both legs.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, "src")
import model_walkforward as mw  # noqa: E402

rng = np.random.default_rng(11)
df = mw.df
pre = df.loc[:"2017", ["y_rev", "spy_y_rev"]].dropna()
BETA = np.polyfit(pre.spy_y_rev, pre.y_rev, 1)[0]
df["y_rev_x"] = df.y_rev - BETA * df.spy_y_rev
P = pd.read_csv("data/derived/preds_snap_x.csv", index_col=0, parse_dates=True)
ic = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]

# ---- 1. IC by year and bootstrap of the difference
by_year = pd.DataFrame({m: P.groupby(P.index.year).apply(lambda g: ic(g[m], g.y)) for m in ["lgbm", "lgbm_no_lev"]})
by_year["difference"] = by_year.lgbm - by_year.lgbm_no_lev
print("IC by year (market-neutral snapback)\n", by_year.round(3).to_string())
months = P.index.to_period("M")
blocks = [P.index[months == m] for m in months.unique()]
diffs = []
for _ in range(2000):
    idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
    s = P.loc[idx]
    diffs.append(ic(s.lgbm, s.y) - ic(s.lgbm_no_lev, s.y))
diffs = np.array(diffs)
d0 = ic(P.lgbm, P.y) - ic(P.lgbm_no_lev, P.y)
print(f"\nIC difference with - without lev features: {d0:.3f}; monthly block bootstrap 90% CI "
      f"[{np.quantile(diffs, .05):.3f}, {np.quantile(diffs, .95):.3f}], P(diff<=0) = {(diffs <= 0).mean():.3f}")

# ---- 2. Placebo
true_ls = df.lev_share.copy()
n = len(df); bl = 20
starts = np.arange(0, n, bl)
placebo_ic = []
for k in range(40):
    order = rng.permutation(len(starts))
    shuffled = np.concatenate([true_ls.values[s:s + bl] for s in starts[order]])[:n]
    df["lev_share"] = shuffled
    df["intensity_1530"] = df.lev_share * np.expm1(df.r_to1530 / 1e4) * 100
    df["intensity_1550"] = df.lev_share * np.expm1(df.r_to1550 / 1e4) * 100
    pr, _ = mw.walk_forward("y_rev_x", mw.FEATS_SNAP)
    m = pr.index.year >= 2018
    placebo_ic.append(ic(pr[m], df.y_rev_x[m]))
df["lev_share"] = true_ls
df["intensity_1530"] = df.lev_share * np.expm1(df.r_to1530 / 1e4) * 100
df["intensity_1550"] = df.lev_share * np.expm1(df.r_to1550 / 1e4) * 100
placebo_ic = np.array(placebo_ic)
real = ic(P.lgbm, P.y)
print(f"\nPlacebo (40 block-shuffles of leveraged-ETF size): IC mean {placebo_ic.mean():.3f}, "
      f"95th pct {np.quantile(placebo_ic, .95):.3f}, max {placebo_ic.max():.3f}; real IC {real:.3f}; "
      f"share of placebos >= real: {(placebo_ic >= real).mean():.3f}")
pd.Series(placebo_ic).to_csv("results/placebo_ic.csv")

# ---- 3. High-flow-only trading, costs on both legs (SOXX notional 1 + SPY notional beta)
inten = df.intensity_1550.reindex(P.index).abs()
rows = []
for thr in [0, 2, 5, 10]:
    for c in [0, 0.5, 1, 2]:
        for name, pos in [("lgbm sign", np.sign(P.lgbm)),
                          ("rule: fade semis-vs-SPY move", -np.sign(df.rel_to1550.reindex(P.index)))]:
            pos = pos if thr == 0 else pos.where(inten > thr, 0)
            r = pos * P.y - 2 * c * (1 + BETA) * (pos != 0)
            a = pos != 0
            rows.append({"|intensity| >": thr, "cost bp/side": c, "strategy": name, "trades": int(a.sum()),
                         "bp/trade": round(r[a].mean(), 2), "ann.ret %": round(r.mean() * 252 / 100, 1),
                         "Sharpe": round(r.mean() / r.std() * np.sqrt(252), 2)})
hf = pd.DataFrame(rows).set_index(["|intensity| >", "cost bp/side", "strategy"])
pd.set_option("display.width", 200)
print("\nHigh-flow-only trading (market-neutral, costs on both legs)\n", hf.to_string())
hf.to_csv("results/high_flow_trading.csv")

# ---- 4. Is the flow just a clock? Two stricter tests.
# (a) Give the model WITHOUT flow features a smooth regime variable: last year's average fund size
#     relative to liquidity (known in advance). If the gain were only "knowing the era", this recovers it.
df["lev_share_250d"] = true_ls.rolling(250, min_periods=60).mean().shift(1)
pr_trend, _ = mw.walk_forward("y_rev_x", mw.BASE + ["lev_share_250d"])
m = pr_trend.index.year >= 2018
ic_trend = ic(pr_trend[m], df.y_rev_x[m])
# (b) Within-year placebo: shuffle 20-day blocks of fund size only WITHIN each calendar year, so the
#     level and trend across years are kept and only the link to the actual day is broken.
within_ic = []
years = df.index.year
for k in range(40):
    shuffled = true_ls.copy()
    for y in np.unique(years):
        pos_y = np.where(years == y)[0]
        bl_starts = np.arange(0, len(pos_y), bl)
        order = rng.permutation(len(bl_starts))
        new = np.concatenate([true_ls.values[pos_y][s:s + bl] for s in bl_starts[order]])
        shuffled.iloc[pos_y] = new
    df["lev_share"] = shuffled
    df["intensity_1530"] = df.lev_share * np.expm1(df.r_to1530 / 1e4) * 100
    df["intensity_1550"] = df.lev_share * np.expm1(df.r_to1550 / 1e4) * 100
    pr, _ = mw.walk_forward("y_rev_x", mw.FEATS_SNAP)
    within_ic.append(ic(pr[m], df.y_rev_x[m]))
df["lev_share"] = true_ls
df["intensity_1530"] = df.lev_share * np.expm1(df.r_to1530 / 1e4) * 100
df["intensity_1550"] = df.lev_share * np.expm1(df.r_to1550 / 1e4) * 100
within_ic = np.array(within_ic)
print(f"\nClock test: model without flow features + lagged 250-day fund size: IC {ic_trend:.3f} "
      f"(without flow {ic(P.lgbm_no_lev, P.y):.3f}, with flow {real:.3f})")
print(f"Within-year placebo (40 runs): IC mean {within_ic.mean():.3f}, 95th pct {np.quantile(within_ic, .95):.3f}, "
      f"max {within_ic.max():.3f}; share >= real: {(within_ic >= real).mean():.3f}")
pd.Series(within_ic).to_csv("results/placebo_within_year_ic.csv")
by_year.to_csv("results/ic_by_year.csv")
print(f"\nhedge beta {BETA:.2f}")
