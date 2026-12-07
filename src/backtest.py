"""Backtest the walk-forward signals with transaction costs.

Each active day is one round trip (enter, exit), so cost = 2 x cost_per_side (bp).
Daily strategy returns are in bp of capital; flat days earn 0. Sharpe uses 252 days.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

df = pd.read_csv("data/processed/model_dataset.csv", index_col=0, parse_dates=True)
bh = np.log(df.close).diff() * 1e4                                   # SOXX buy-and-hold, bp/day


def stats(pos, y, cost_side):
    pos = pos.fillna(0)
    r = pos * y - 2 * cost_side * (pos != 0)
    active = pos != 0
    cum = r.cumsum() / 100                                            # % (simple sum of bp)
    dd = (cum - cum.cummax()).min()
    return {
        "trades": int(active.sum()),
        "bp/trade": round(r[active].mean(), 2) if active.any() else np.nan,
        "ann.ret %": round(r.mean() * 252 / 100, 1),
        "Sharpe": round(r.mean() / r.std() * np.sqrt(252), 2) if r.std() > 0 else np.nan,
        "maxDD %": round(dd, 1),
        "hit %": round(100 * (r[active] > 0).mean(), 1) if active.any() else np.nan,
        "corr B&H": round(r.corr(bh.reindex(r.index)), 2),
    }


def top_quantile(pred, q=0.7, win=250):
    """Trade only when |pred| exceeds the q-quantile of the previous `win` predictions (no look-ahead)."""
    thr = pred.abs().rolling(win, min_periods=60).quantile(q).shift(1)
    return np.sign(pred).where(pred.abs() > thr, 0)


def evaluate(tag, rules, costs=(0, 1, 2)):
    P = pd.read_csv(f"data/derived/preds_{tag}.csv", index_col=0, parse_dates=True)
    y = P.y
    print(f"\n=== {tag}: {P.index.min().date()} to {P.index.max().date()}, {len(P)} days (out of sample)")
    fit = []
    for m in ["lgbm", "lgbm_no_lev", "ols_all", "ols_simple"]:
        ic = spearmanr(P[m], y, nan_policy="omit")[0]
        r2 = 1 - ((y - P[m]) ** 2).sum() / (y ** 2).sum()
        hit = (np.sign(P[m]) == np.sign(y)).mean()
        fit.append({"model": m, "IC (Spearman)": round(ic, 3), "OOS R2 % vs 0": round(100 * r2, 2),
                    "direction hit %": round(100 * hit, 1)})
    print(pd.DataFrame(fit).set_index("model").to_string())
    strategies = {f"{m} sign": np.sign(P[m]) for m in ["lgbm", "lgbm_no_lev", "ols_all", "ols_simple"]}
    strategies.update({f"{m} top30%": top_quantile(P[m]) for m in ["lgbm", "lgbm_no_lev", "ols_all"]})
    strategies.update({k: v.reindex(P.index) for k, v in rules.items()})
    out = []
    for c in costs:
        for name, pos in strategies.items():
            out.append({"cost bp/side": c, "strategy": name, **stats(pos, y, c)})
    res = pd.DataFrame(out).set_index(["cost bp/side", "strategy"])
    print(res.to_string())
    res.to_csv(f"results/backtest_{tag}.csv")
    # per-year Sharpe at 1bp/side for the main strategies
    yrs = {}
    for name in ["lgbm sign", "lgbm_no_lev sign", "ols_simple sign", list(rules)[0]]:
        pos = strategies[name].fillna(0)
        r = pos * y - 2 * 1 * (pos != 0)
        yrs[name] = r.groupby(r.index.year).apply(lambda s: round(s.mean() / s.std() * np.sqrt(252), 2))
    print("\nSharpe by year (1 bp/side):"); print(pd.DataFrame(yrs).T.to_string())
    return P


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    snap_rules = {
        "RULE always long overnight": pd.Series(1.0, index=df.index),
        "RULE fade 15:30-15:50 move": -np.sign(df.y_mid),
        "RULE fade day's move (to 15:50)": -np.sign(df.r_to1550),
        "RULE fade if |intensity|>5%": -np.sign(df.intensity_1550).where(df.intensity_1550.abs() > 5, 0),
    }
    late_rules = {
        "RULE follow flow (sign r_to1530)": np.sign(df.r_to1530),
        "RULE Gao momentum (sign r_first30)": np.sign(df.r_first30),
        "RULE fade if |intensity|>5%": -np.sign(df.intensity_1530).where(df.intensity_1530.abs() > 5, 0),
        "RULE always long": pd.Series(1.0, index=df.index),
    }
    evaluate("snap", snap_rules)
    evaluate("late", late_rules)
