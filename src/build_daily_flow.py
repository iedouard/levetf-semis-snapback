"""Build the daily leveraged-ETF rebalancing flow estimate from the Bloomberg workbook.

Flow_t = sum_i AUM_{i,t-1} * L_i * (L_i - 1) * r_{index(i),t}
AUM is reconstructed as unadjusted shares outstanding x NAV (Bloomberg FUND_TOTAL_ASSETS
is only monthly for SOXL/SOXS before mid-2014). Each fund is matched to the index it tracked on that date.
"""
import numpy as np, pandas as pd, sys
RAW = sys.argv[1]; OUT = sys.argv[2]

def sheet(name):
    df = pd.read_excel(RAW, sheet_name=name, header=0, skiprows=[1]).replace("#N/A N/A", np.nan)
    df = df.rename(columns={df.columns[0]: "date"}).dropna(subset=["date"]).set_index("date")
    return df.apply(pd.to_numeric, errors="coerce")

FUNDS = {"SOXL": 3, "SOXS": -3, "USD": 2, "SSG": -2}
# Trading calendar = the days the funds report (index sheets carry a few holiday rows).
CAL = sheet("SOXL").index
idx = pd.DataFrame({k: sheet(k)["PX_LAST"] for k in ["SOX", "ICESEMIT", "DJUSSCT", "SOXX"]}).reindex(CAL)
# Index returns on the fund calendar. ICESEMIT has 51 missing closes (and SOX one): a return that
# would span a gap is replaced by SOXX's return that day (SOXX tracks the same index, corr > 0.99).
ridx = idx.pct_change(fill_method=None)
n_fill = ridx[["SOX", "ICESEMIT", "DJUSSCT"]].isna().sum().to_dict()
for k in ["SOX", "ICESEMIT", "DJUSSCT"]:
    ridx[k] = ridx[k].fillna(ridx["SOXX"])
print("index returns filled from SOXX (missing closes):", n_fill)

f = {}
for k in FUNDS:
    d = sheet(k)
    aum = (d["EQY_SH_OUT"] * d["FUND_NET_ASSET_VAL"]).where(lambda s: s > 0)
    aum = aum.fillna(d["FUND_TOTAL_ASSETS"])            # fallback where shares/NAV missing
    nav_r = d["FUND_NET_ASSET_VAL"].pct_change(fill_method=None)
    jump = d["EQY_SH_OUT"] / d["EQY_SH_OUT"].shift()
    nav_r[(jump > 1.8) | (jump < 0.55)] = np.nan          # split days
    f[k] = pd.DataFrame({"aum": aum, "nav_r": nav_r})

# Which index did SOXL/SOXS track? Pick the one with smaller rolling tracking error.
te_sox = (f["SOXL"].nav_r - 3 * ridx["SOX"]).abs().rolling(20, min_periods=10).median()
te_ice = (f["SOXL"].nav_r - 3 * ridx["ICESEMIT"]).abs().rolling(20, min_periods=10).median()
after = (te_ice < te_sox) & (te_ice.index >= "2021-01-01")
switch = after[after].index.min()
print("SOXL/SOXS index switch (SOX -> ICESEMIT) detected around:", switch.date())

r_direx = ridx["SOX"].where(ridx.index < switch, ridx["ICESEMIT"])
r_map = {"SOXL": r_direx, "SOXS": r_direx, "USD": ridx["DJUSSCT"], "SSG": ridx["DJUSSCT"]}

out = pd.DataFrame(index=idx.index)
for k, L in FUNDS.items():
    a_prev = f[k].aum.reindex(out.index).shift(1)
    out[f"aum_{k}"] = a_prev                                          # $M (shares in M x NAV), previous close
    out[f"gamma_{k}"] = a_prev * L * (L - 1) * 0.01                   # $M traded per 1% index move
    out[f"flow_{k}"] = a_prev * L * (L - 1) * r_map[k].reindex(out.index)  # $M, + = buy at close
    out[f"te_{k}_bp"] = (f[k].nav_r.reindex(out.index) - L * r_map[k].reindex(out.index)) * 1e4
out["gamma_total"] = out.filter(like="gamma_").sum(axis=1, min_count=1)
out["flow_total"] = out[[f"flow_{k}" for k in FUNDS]].sum(axis=1, min_count=1)
out["r_index"] = r_direx
out["sox_turnover_M"] = pd.read_excel(RAW, sheet_name="TURNOVER", header=0, skiprows=[1], usecols=[0, 1]
                        ).set_index("SOX Index")["TURNOVER"].pipe(pd.to_numeric, errors="coerce").reindex(out.index) / 1e3
out["turnover_20d_M"] = out["sox_turnover_M"].rolling(20, min_periods=10).median().shift(1)
out["flow_intensity"] = out["flow_total"] / out["turnover_20d_M"]   # flow as share of typical daily $ volume
out["vix"] = sheet("VIX")["PX_LAST"].reindex(out.index).ffill(limit=3)
out = out.loc["2012-01-04": "2026-11-24"]
out.to_csv(OUT, float_format="%.6g")
print(out.shape, out.index.min().date(), out.index.max().date())
