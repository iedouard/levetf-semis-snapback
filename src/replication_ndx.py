"""Pre-registered extension E1: Nasdaq-100 replication (see PREREGISTRATION.md).

Same features, LightGBM settings, folds, targets, decision time and cost grid as the semiconductor study.
Funds TQQQ (+3), SQQQ (-3), QLD (+2), QID (-2), PSQ (-1), all tracking the NDX; traded ETF QQQ;
hedge SPY; liquidity = NDX reported turnover. Run with CLOSE_MODE=close (pre-specified) and
CLOSE_MODE=vwap (sensitivity: closing-auction price proxy).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import build_intraday_dataset as bid  # noqa: E402
import model_walkforward as mw  # noqa: E402

MODE = os.environ.get("CLOSE_MODE", "close")
FUNDS = {"TQQQ": 3, "SQQQ": -3, "QLD": 2, "QID": -2, "PSQ": -1}
D = "data/raw/ndx"
rng = np.random.default_rng(11)
ic = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]


def read(name):
    d = pd.read_excel(f"{D}/{name}.xlsx", header=0, skiprows=[1]).replace("#N/A N/A", np.nan)
    d = d.rename(columns={d.columns[0]: "date"}).dropna(subset=["date"]).set_index("date")
    return d.apply(pd.to_numeric, errors="coerce").loc[:"2026-11-24"]


# ---- daily flow (same definitions as build_daily_flow.py)
cal = read("TQQQ").index
r_ndx = read("NDX").PX_LAST.reindex(cal).pct_change(fill_method=None)
flow = pd.DataFrame(index=cal)
gam, fl = [], []
for f, L in FUNDS.items():
    d = read(f).reindex(cal)
    a_prev = (d.EQY_SH_OUT * d.FUND_NET_ASSET_VAL).where(lambda s: s > 0).fillna(d.FUND_TOTAL_ASSETS).shift(1)
    gam.append(a_prev * L * (L - 1) * 0.01)
    fl.append(a_prev * L * (L - 1) * r_ndx)
flow["gamma_total"] = pd.concat(gam, axis=1).sum(axis=1, min_count=1)
flow["flow_total"] = pd.concat(fl, axis=1).sum(axis=1, min_count=1)
turn = read("NDX_TURNOVER").TURNOVER.reindex(cal) / 1e3
flow["turnover_20d_M"] = turn.rolling(20, min_periods=10).median().shift(1)
vix = pd.read_excel("data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx", sheet_name="VIX",
                    header=0, skiprows=[1]).set_index("VIX Index")["PX_LAST"]
flow["vix"] = pd.to_numeric(vix, errors="coerce").reindex(cal).ffill(limit=3)

# ---- intraday table and 15:50 features (same code as the main study)
df = bid.assemble("QQQ", flow)
df["y_mid"] = df.y_late - df.y_last10
df["r_to1550"] = df.r_to1530 + df.y_mid
df["intensity_1550"] = df.gamma_total * np.expm1(df.r_to1550 / 1e4) * 100 / df.turnover_20d_M * 100
df["spy_y_mid"] = df.spy_y_late - df.spy_y_last10
df["spy_r_to1550"] = df.spy_r_to1530 + df.spy_y_mid
df["rel_to1550"] = df.r_to1550 - df.spy_r_to1550
pre = df.loc[:"2017", ["y_rev", "spy_y_rev"]].dropna()
BETA = np.polyfit(pre.spy_y_rev, pre.y_rev, 1)[0]
df["y_rev_x"] = df.y_rev - BETA * df.spy_y_rev
mw.df = df                                                  # point the walk-forward functions at QQQ

if __name__ == "__main__":
    print(f"=== Nasdaq-100 replication, close = {MODE}; {len(df)} days, beta {BETA:.2f}")
    g = flow.gamma_total.groupby(flow.index.year).last()
    print("trade per 1% move ($M, year end):", g.round(0).loc[[2016, 2019, 2021, 2023, 2026]].to_dict())
    print("median |intensity| % by year:", (df.intensity_1550.abs().groupby(df.index.year).median()).round(2).to_dict())
    # Q1 snapback by period
    for lab, (a, b) in {"2016-19": ("2016", "2019"), "2020-21": ("2020", "2021"), "2022-26": ("2022", "2026")}.items():
        r = smf.ols("y_rev ~ y_late", df.loc[a:b]).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        print(f"Q1 {lab}: reversed {-100 * r.params.y_late:.0f}% (t = {r.tvalues.y_late:.1f})")
    # Q2 IC with vs without flow
    P = pd.DataFrame({"lgbm": mw.walk_forward("y_rev_x", mw.FEATS_SNAP)[0],
                      "lgbm_no_lev": mw.walk_forward("y_rev_x", mw.BASE)[0], "y": df.y_rev_x})
    P = P[P.index.year >= 2018].dropna()
    ic_l, ic_n = ic(P.lgbm, P.y), ic(P.lgbm_no_lev, P.y)
    months = P.index.to_period("M"); blocks = [np.where(months == m)[0] for m in months.unique()]
    diffs = []
    for _ in range(2000):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        s = P.iloc[idx]; diffs.append(ic(s.lgbm, s.y) - ic(s.lgbm_no_lev, s.y))
    diffs = np.array(diffs)
    print(f"Q2 IC with flow {ic_l:.3f}, without {ic_n:.3f}; diff 90% CI [{np.quantile(diffs, .05):.3f}, "
          f"{np.quantile(diffs, .95):.3f}], P(<=0) = {(diffs <= 0).mean():.3f}; n = {len(P)}")
    for m in ["lgbm", "lgbm_no_lev"]:
        pos = np.sign(P[m])
        for c in [0, 1]:
            r = pos * P.y - 2 * c * (1 + BETA) * (pos != 0)
            print(f"   {m} Sharpe {c}bp: {r.mean() / r.std() * np.sqrt(252):.2f}  gross bp {(pos * P.y).mean():.2f}" if c == 0
                  else f"   {m} Sharpe {c}bp: {r.mean() / r.std() * np.sqrt(252):.2f}")
    # Q3 placebos
    true_ls = df.lev_share.copy(); n = len(df); bl = 20; starts = np.arange(0, n, bl); years = df.index.year
    out = {"across": [], "within": []}
    for kind in out:
        for k in range(40):
            if kind == "across":
                order = rng.permutation(len(starts))
                sh = np.concatenate([true_ls.values[s:s + bl] for s in starts[order]])[:n]
            else:
                sh = true_ls.values.copy()
                for y in np.unique(years):
                    py = np.where(years == y)[0]; bs = np.arange(0, len(py), bl)
                    sh[py] = np.concatenate([true_ls.values[py][s:s + bl] for s in bs[rng.permutation(len(bs))]])
            df["lev_share"] = sh
            df["intensity_1530"] = df.lev_share * np.expm1(df.r_to1530 / 1e4) * 100
            df["intensity_1550"] = df.lev_share * np.expm1(df.r_to1550 / 1e4) * 100
            pr = mw.walk_forward("y_rev_x", mw.FEATS_SNAP)[0].reindex(P.index)
            out[kind].append(ic(pr, P.y))
    df["lev_share"] = true_ls
    df["intensity_1530"] = df.lev_share * np.expm1(df.r_to1530 / 1e4) * 100
    df["intensity_1550"] = df.lev_share * np.expm1(df.r_to1550 / 1e4) * 100
    for kind, v in out.items():
        v = np.array(v)
        print(f"Q3 {kind}-year placebo: mean IC {v.mean():.3f}, 95th pct {np.quantile(v, .95):.3f}; "
              f"real beats {int((v < ic_l).sum())} of 40")
    # Q4 the one carried-over rule: fade QQQ-vs-SPY when |intensity| > 10%
    inten = df.intensity_1550.reindex(P.index).abs()
    pos = (-np.sign(df.rel_to1550.reindex(P.index))).where(inten > 10, 0)
    a = pos != 0
    print(f"Q4 rule: {int(a.sum())} trading days (by year {pd.Series(a.values, P.index).groupby(P.index.year).sum().to_dict()})")
    if a.sum() > 0:
        for c in [0, 1, 2]:
            r = pos * P.y - 2 * c * (1 + BETA) * a
            print(f"   cost {c}bp: {r[a].mean():.2f} bp/trade, Sharpe {r.mean() / r.std() * np.sqrt(252):.2f}")
    P.to_csv(f"data/derived/preds_ndx_{MODE}.csv", float_format="%.5g")
