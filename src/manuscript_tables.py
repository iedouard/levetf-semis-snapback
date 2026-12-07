"""Regenerate every table and in-text number of the manuscript that is not already written by an
earlier pipeline step, so that each reported figure can be traced to code.

Outputs (all aggregated; no daily price or return series):
  results/tables/T1_flow_by_year.csv          Section 3.1 table (+ every year, not only those shown)
  results/tables/T2_reversal_by_period.csv    Section 3.2 / Figure 2 reversal shares
  results/tables/T3_directional_snapback.csv  Section 3.3 table
  results/tables/T4_market_neutral.csv        Section 3.4 main table
  results/tables/T5_error_analysis.csv        Section 3.4 error analysis (VIX and flow terciles)
  results/tables/shap_importance.csv          Figure 4 values (mean |SHAP| per feature, all three models)
  results/tables/data_validation.csv          Sections 2.2-2.3 data checks
  results/key_numbers.csv                     every remaining in-text number, with its section

Run after model_walkforward.py, backtest.py, robustness.py and extensions.py (see run_all.sh).
"""
import glob
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

sys.path.insert(0, "src")
RAW = "data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx"
OUT = "results/tables"
KEY = []                                               # (section, item, value)
key = lambda sec, item, val: KEY.append({"section": sec, "item": item, "value": val})
ic = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]
sharpe = lambda r: r.mean() / r.std() * np.sqrt(252)

flow = pd.read_csv("data/processed/daily_flow.csv", index_col=0, parse_dates=True)
d = pd.read_csv("data/processed/model_dataset.csv", index_col=0, parse_dates=True)
pre = d.loc[:"2017", ["y_rev", "spy_y_rev"]].dropna()
BETA = np.polyfit(pre.spy_y_rev, pre.y_rev, 1)[0]
key("2.3", "SOXX hedge beta (2016-17)", round(BETA, 2))


def sheet(name):
    x = pd.read_excel(RAW, sheet_name=name, header=0, skiprows=[1]).replace("#N/A N/A", np.nan)
    x = x.rename(columns={x.columns[0]: "date"}).dropna(subset=["date"]).set_index("date")
    return x.apply(pd.to_numeric, errors="coerce")


# =====================================================================================
# Section 3.1: size of the rebalancing trade
# =====================================================================================
yr = flow.index.year
inten = flow.flow_intensity.abs() * 100                      # % of 20-day median reported turnover
t1 = pd.DataFrame({
    "trade per 1% move, year end ($M)": flow.gamma_total.groupby(yr).last().round(0),
    "median daily |trade| ($M)": flow.flow_total.abs().groupby(yr).median().round(0),
    "median |intensity| %": inten.groupby(yr).median().round(1),
    "95th pct |intensity| %": inten.groupby(yr).quantile(0.95).round(1),
})
t1.index.name = "year"
t1.to_csv(f"{OUT}/T1_flow_by_year.csv")
print("T1 flow by year\n", t1.to_string())
g = flow.loc["2022":"2026"]
tot = g.filter(like="gamma_").drop(columns="gamma_total").sum()
for k in ["SOXL", "SOXS"]:
    key("3.1", f"{k} share of rebalancing trade 2022-26 (%)", round(100 * tot[f"gamma_{k}"] / tot.sum(), 0))
big = flow.flow_total.idxmin()
key("3.1", "largest selling day", str(big.date()))
key("3.1", "largest day: index return (%)", round(100 * flow.r_index[big], 1))
key("3.1", "largest day: estimated trade ($bn)", round(flow.flow_total[big] / 1e3, 1))
key("3.1", "largest day: trade / 20d median reported turnover (%)", round(inten[big], 0))
key("3.1", "30 Oct 2026: estimated trade ($bn)", round(flow.flow_total["2026-10-30"] / 1e3, 1))
key("Abstract", "trade per 1% move, 2012 year end ($M)", round(flow.gamma_total.loc["2012"].iloc[-1], 0))
key("Abstract", "trade per 1% move, last day ($M)", round(flow.gamma_total.iloc[-1], 0))

# =====================================================================================
# Sections 2.2-2.3: data validation
# =====================================================================================
val = []
FUNDS = {"SOXL": 3, "SOXS": -3, "USD": 2, "SSG": -2}
for k in FUNDS:
    s = sheet(k)
    ratio = (s.EQY_SH_OUT * s.FUND_NET_ASSET_VAL / s.FUND_TOTAL_ASSETS).dropna()
    val.append({"check": f"{k}: shares x NAV / total assets, median", "value": round(ratio.median(), 3)})
    val.append({"check": f"{k}: total assets field first date", "value": str(s.FUND_TOTAL_ASSETS.first_valid_index().date())})
    has = s.FUND_TOTAL_ASSETS.notna().astype(int)
    run = has.rolling(20).sum()                                   # first 20 consecutive daily values
    val.append({"check": f"{k}: total assets reported daily from", "value":
                str(has.index[has.index.get_loc(run[run == 20].index.min()) - 19].date())})
    nav_jump = s.FUND_NET_ASSET_VAL / s.FUND_NET_ASSET_VAL.shift()
    val.append({"check": f"{k}: reverse splits 2012-2026 (NAV jumps > 1.8x)", "value": int((nav_jump > 1.8).sum())})
    val.append({"check": f"{k}: median |tracking error| vs matched index (bp)",
                "value": round(flow[f"te_{k}_bp"].abs().median(), 1)})
te_fy = pd.DataFrame({k: flow[f"te_{k}_bp"].abs().groupby(flow.index.year).median() for k in FUNDS})
val.append({"check": "median |tracking error| by fund and year after matching: min-max (bp)",
            "value": f"{te_fy.min().min():.1f}-{te_fy.max().max():.1f}"})
idx = pd.DataFrame({k: sheet(k)["PX_LAST"] for k in ["SOX", "ICESEMIT", "SOXX"]}).reindex(flow.index)
cal = sheet("SOXL").index
nav_r = sheet("SOXL").FUND_NET_ASSET_VAL.pct_change(fill_method=None).reindex(flow.index)
r = idx.pct_change(fill_method=None)
for per in ["2021-08", "2021-09"]:
    for k in ["SOX", "ICESEMIT"]:
        te = ((nav_r - 3 * r[k]).abs() * 1e4).loc[per].median()
        val.append({"check": f"SOXL median |TE| vs {k}, {per} (bp)", "value": round(te, 1)})
ice = pd.read_excel(RAW, sheet_name="ICESEMIT", header=0, skiprows=[1]).set_index("ICESEMIT Index")["PX_LAST"]
ice = pd.to_numeric(ice.replace("#N/A N/A", np.nan), errors="coerce")
val.append({"check": "ICESEMIT missing closes in the Bloomberg sheet", "value": int(ice.isna().sum())})
val.append({"check": "ICESEMIT: fund trading days after launch without a close", "value":
            int((~cal[cal >= "2012-09-21"].isin(ice.dropna().index)).sum())})
sox_vol = sheet("SOX").PX_VOLUME
val.append({"check": "SOX reported volume, 2012 median (M shares)", "value": round(sox_vol.loc["2012"].median() / 1e6, 0)})
val.append({"check": "SOX reported turnover, 2012 median ($M)", "value": round(flow.sox_turnover_M.loc["2012"].median(), 0)})

import exchange_calendars as xc                                       # noqa: E402
sched = xc.get_calendar("XNYS").schedule.loc["2016-01-04":"2026-11-24"]
cl = sched["close"].dt.tz_convert("America/New_York")
val.append({"check": "NYSE early-close sessions 2016-2026", "value": int((cl.dt.hour < 16).sum())})
for sym in ["SOXX", "SOXL", "SOXS", "SPY"]:
    b = pd.concat(pd.read_parquet(f, columns=["timestamp", "close"]) for f in glob.glob(f"data/raw/alpaca_1min/{sym}_*.parquet"))
    t = b.timestamp.dt.tz_convert("America/New_York")
    mm = t.dt.hour * 60 + t.dt.minute
    reg = b[(mm >= 570) & (mm < 960)]
    val.append({"check": f"{sym}: Alpaca regular sessions / NYSE sessions / duplicate regular-session bars / non-positive prices",
                "value": f"{reg.timestamp.dt.tz_convert('America/New_York').dt.date.nunique()} / {len(sched)} / "
                         f"{int(reg.timestamp.duplicated().sum())} / {int((reg.close <= 0).sum())}"})
val.append({"check": "intraday sample days", "value": len(d)})
val.append({"check": "intraday sample first / last day", "value": f"{d.index.min().date()} / {d.index.max().date()}"})
bb = sheet("SOXX").PX_LAST.reindex(d.index)
val.append({"check": "Alpaca 16:00 close vs Bloomberg close, median |diff| (bp)",
            "value": round((np.log(d.close / bb).abs() * 1e4).median(), 1)})
val.append({"check": "Alpaca vs Bloomberg daily return correlation",
            "value": round(np.log(d.close).diff().corr(np.log(bb).diff()), 3)})
# 5-minute validation: Bloomberg 5-min SOXX bars (UTC stamps) vs Alpaca 1-min bars resampled
b5 = pd.read_excel(RAW, sheet_name="SOXX_5MIN", header=None, names=["t", "px"]).dropna()
# Bloomberg intraday stamps are in the terminal's local time (Madrid); bar value = last price in the bar
b5["t"] = pd.to_datetime(b5.t).dt.tz_localize("Europe/Madrid", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("America/New_York").dt.tz_localize(None)
b5 = b5.dropna().set_index("t").px
a1 = pd.concat(pd.read_parquet(f) for f in glob.glob("data/raw/alpaca_1min/SOXX_2026.parquet"))
a1["t"] = a1.timestamp.dt.tz_convert("America/New_York").dt.tz_localize(None)
a5 = a1.set_index("t").close.resample("5min").last()
both = pd.concat({"bb": b5, "al": a5}, axis=1, sort=True).dropna()
m = both.index.hour * 60 + both.index.minute
both = both[(m >= 570) & (m < 960)]
rets = np.log(both).groupby(both.index.date).diff().dropna()
rets = rets[rets.abs().max(axis=1) < 0.05]                            # drop split-day jump in the unadjusted series
val.append({"check": "Alpaca vs Bloomberg 5-min return correlation (2026 overlap)", "value": round(rets.bb.corr(rets.al), 3)})
val.append({"check": "5-min overlap: number of returns", "value": len(rets)})
pd.DataFrame(val).to_csv(f"{OUT}/data_validation.csv", index=False)
print(pd.DataFrame(val).to_string())

# =====================================================================================
# Section 3.2: winsorized regression and reversal shares (Figure 2)
# =====================================================================================
wz = lambda s: s.clip(*s.quantile([0.01, 0.99]))
w = d.assign(y_late_w=wz(d.y_late), r_w=wz(d.r_to1530), i_w=wz(d.intensity_1530))
res = smf.ols("y_late_w ~ r_w + i_w", w).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
key("3.2", "late return on r_to1530 + intensity, all variables winsorized 1/99: intensity t", round(res.tvalues.i_w, 1))
rows = []
for a, b in [("2016", "2019"), ("2020", "2021"), ("2022", "2026"), ("2016", "2026")]:
    r_ = smf.ols("y_rev ~ y_late", d.loc[a:b]).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    rows.append({"period": f"{a}-{b[2:]}", "n": int(r_.nobs), "share reversed %": round(-100 * r_.params.y_late, 0),
                 "t": round(r_.tvalues.y_late, 1), "95% CI low %": round(-100 * (r_.params.y_late + 1.96 * r_.bse.y_late), 0),
                 "95% CI high %": round(-100 * (r_.params.y_late - 1.96 * r_.bse.y_late), 0)})
t2 = pd.DataFrame(rows)
t2.to_csv(f"{OUT}/T2_reversal_by_period.csv", index=False)
print("\nT2 reversal\n", t2.to_string())

# =====================================================================================
# Section 3.3: directional snapback (SOXX, close -> next 10:00), 1 bp per side
# =====================================================================================
S = pd.read_csv("data/derived/preds_snap.csv", index_col=0, parse_dates=True)
bt = pd.read_csv("results/backtest_snap.csv").set_index(["cost bp/side", "strategy"])
lab = {"RULE always long overnight": "Always long overnight (benchmark)", "lgbm sign": "LightGBM, every day",
       "lgbm top30%": "LightGBM, most confident 30% of days",
       "lgbm_no_lev top30%": "LightGBM without flow features, most confident 30%",
       "ols_simple sign": "Simple OLS on the day's move and the 15:30-15:50 move", "ols_all sign": "OLS, all features"}
t3 = bt.loc[1].loc[list(lab), ["Sharpe", "bp/trade", "maxDD %", "trades"]].rename(index=lab)
t3.to_csv(f"{OUT}/T3_directional_snapback.csv")
print("\nT3\n", t3.to_string())
key("3.3", "LightGBM long share (%)", round(100 * (S.lgbm > 0).mean(), 0))
key("3.3", "simple OLS long share (%)", round(100 * (S.ols_simple > 0).mean(), 0))
sh = S.ols_simple < 0
key("3.3", "LightGBM short trades: mean gross return (bp)", round((-S.y[S.lgbm < 0]).mean(), 2))
key("3.3", "simple OLS short trades: mean return, gross (bp)", round((-S.y[sh]).mean(), 1))
# Sharpe difference simple OLS minus always long, net 1 bp/side, monthly block bootstrap
rng = np.random.default_rng(11)
ra = np.sign(S.ols_simple) * S.y - 2
rb = S.y - 2
months = S.index.to_period("M"); blocks = [np.where(months == mm)[0] for mm in months.unique()]
diffs = []
for _ in range(2000):
    ii = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
    diffs.append(sharpe(ra.iloc[ii]) - sharpe(rb.iloc[ii]))
key("3.3", "Sharpe difference simple OLS - always long, 1 bp", round(sharpe(ra) - sharpe(rb), 2))
key("3.3", "bootstrap p (difference <= 0)", round((np.array(diffs) <= 0).mean(), 2))
bl = pd.read_csv("results/backtest_late.csv").set_index(["cost bp/side", "strategy"])
key("3.3", "15:30-close follow-the-flow Sharpe, 1 bp", bl.loc[(1, "RULE follow flow (sign r_to1530)"), "Sharpe"])
key("3.3", "15:30-close Gao momentum Sharpe, 1 bp", bl.loc[(1, "RULE Gao momentum (sign r_first30)"), "Sharpe"])
key("3.3", "15:30-close fade |intensity|>5%: gross bp/trade", bl.loc[(0, "RULE fade if |intensity|>5%"), "bp/trade"])
key("3.3", "15:30-close fade |intensity|>5%: Sharpe 0 bp", bl.loc[(0, "RULE fade if |intensity|>5%"), "Sharpe"])
key("3.3", "15:30-close fade |intensity|>5%: Sharpe 1 bp", bl.loc[(1, "RULE fade if |intensity|>5%"), "Sharpe"])

# =====================================================================================
# Section 3.4: market-neutral snapback
# =====================================================================================
import model_walkforward as mw                                        # noqa: E402
P = pd.read_csv("data/derived/preds_snap_x.csv", index_col=0, parse_dates=True)
mw.df["y_rev_x"] = mw.df.y_rev - BETA * mw.df.spy_y_rev
P["ols_no_lev"] = mw.walk_forward_ols("y_rev_x", mw.BASE).reindex(P.index)
P["rule"] = -d.rel_to1550.reindex(P.index)
names = {"lgbm": "LightGBM, with flow features", "lgbm_no_lev": "LightGBM, without flow features",
         "ols_all": "OLS, all features", "ols_no_lev": "OLS, without flow features",
         "rule": "Rule: fade the semis-vs-SPY move"}
rows = []
for k, nm in names.items():
    pos = np.sign(P[k])
    row = {"model": nm, "IC": round(ic(P[k], P.y), 3), "gross bp/trade": round((pos * P.y)[pos != 0].mean(), 1)}
    for c in [0, 0.5, 1, 2]:
        rr = pos * P.y - 2 * c * (1 + BETA) * (pos != 0)
        row[f"Sharpe {c} bp"] = round(sharpe(rr), 2)
        if c == 0.5:
            cum = rr.cumsum() / 100
            row["maxDD 0.5 bp (pp)"] = round((cum - cum.cummax()).min(), 0)
    rows.append(row)
t4 = pd.DataFrame(rows).set_index("model")
t4.to_csv(f"{OUT}/T4_market_neutral.csv")
print("\nT4\n", t4.to_string())

iy = pd.read_csv("results/ic_by_year.csv", index_col=0)
key("3.4", "years with positive IC gain from flow features", ", ".join(str(y) for y in iy.index[iy.difference > 0]))
key("3.4", "years with negative LightGBM IC", ", ".join(str(y) for y in iy.index[iy.lgbm < 0]))
pa = pd.read_csv("results/placebo_ic.csv", index_col=0).iloc[:, 0]
pw = pd.read_csv("results/placebo_within_year_ic.csv", index_col=0).iloc[:, 0]
real = ic(P.lgbm, P.y)
key("3.4", "across-year placebos beaten (of 40)", int((pa < real).sum()))
key("3.4", "across-year placebo mean IC", round(pa.mean(), 3))
key("3.4", "within-year placebos beaten (of 40)", int((pw < real).sum()))
key("3.4", "within-year placebo mean IC", round(pw.mean(), 3))
key("3.4", "IC difference with - without flow features", round(real - ic(P.lgbm_no_lev, P.y), 3))
key("3.4", "bootstrap 90% CI and clock-test IC", "see results/robustness.txt")

# SHAP importance (Figure 4), aggregated
imp = {t: pd.read_csv(f"data/derived/shap_{t}.csv", index_col=0).abs().mean() for t in ["snap_x", "snap", "late"]}
imp = pd.DataFrame(imp).round(3).sort_values("snap_x", ascending=False)
imp.index.name = "feature"
imp.to_csv(f"{OUT}/shap_importance.csv")
key("3.4", "SHAP rank 1 / rank 2 (market-neutral model)", f"{imp.index[0]} / {imp.index[1]}")

# Error analysis: terciles of previous VIX close and of |flow intensity at 15:50|, out-of-sample days
E = P.join(d[["vix_prev", "intensity_1550"]])
rows = []
for var, lab_ in [("vix_prev", "VIX"), ("intensity_1550", "|flow intensity|")]:
    s = E[var].abs() if var == "intensity_1550" else E[var]
    terc = pd.qcut(s, 3, labels=["bottom", "middle", "top"])
    for tname, gdf in E.groupby(terc, observed=True):
        pos = np.sign(gdf.lgbm)
        rows.append({"split": lab_, "tercile": tname, "n": len(gdf), "IC with flow": round(ic(gdf.lgbm, gdf.y), 3),
                     "IC without flow": round(ic(gdf.lgbm_no_lev, gdf.y), 3),
                     "gross bp/trade": round((pos * gdf.y).mean(), 1)})
t5 = pd.DataFrame(rows)
t5.to_csv(f"{OUT}/T5_error_analysis.csv", index=False)
print("\nT5\n", t5.to_string())

pd.DataFrame(KEY).to_csv("results/key_numbers.csv", index=False)
print("\nkey numbers\n", pd.DataFrame(KEY).to_string())
