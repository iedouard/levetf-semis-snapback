"""Sensitivity check: measure the official close by the volume-weighted price of the closing-auction
minute (CLOSE_MODE=vwap) instead of its last trade. Noise in the measured close mechanically creates
reversal between the late return (ending at the close) and the snapback (starting at it), so the
snapback slope is re-estimated with the cleaner close. Semiconductor sample (SOXX)."""
import os
os.environ["CLOSE_MODE"] = "vwap"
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

flow = pd.read_csv("data/processed/daily_flow.csv", index_col=0, parse_dates=True)
df = bid.assemble("SOXX", flow)
df["y_mid"] = df.y_late - df.y_last10
df["r_to1550"] = df.r_to1530 + df.y_mid
df["intensity_1550"] = df.gamma_total * np.expm1(df.r_to1550 / 1e4) * 100 / df.turnover_20d_M * 100
df["spy_y_mid"] = df.spy_y_late - df.spy_y_last10
df["spy_r_to1550"] = df.spy_r_to1530 + df.spy_y_mid
df["rel_to1550"] = df.r_to1550 - df.spy_r_to1550
pre = df.loc[:"2017", ["y_rev", "spy_y_rev"]].dropna()
beta = np.polyfit(pre.spy_y_rev, pre.y_rev, 1)[0]
df["y_rev_x"] = df.y_rev - beta * df.spy_y_rev
mw.df = df
print(f"SOXX, close = vwap of the auction minute; {len(df)} days, beta {beta:.2f}")
for lab, (a, b) in {"2016-19": ("2016", "2019"), "2020-21": ("2020", "2021"), "2022-26": ("2022", "2026")}.items():
    r = smf.ols("y_rev ~ y_late", df.loc[a:b]).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    print(f"snapback {lab}: reversed {-100 * r.params.y_late:.0f}% (t = {r.tvalues.y_late:.1f})")
P = pd.DataFrame({"lgbm": mw.walk_forward("y_rev_x", mw.FEATS_SNAP)[0],
                  "lgbm_no_lev": mw.walk_forward("y_rev_x", mw.BASE)[0], "y": df.y_rev_x})
P = P[P.index.year >= 2018].dropna()
for m in ["lgbm", "lgbm_no_lev"]:
    pos = np.sign(P[m]); r0 = pos * P.y; r1 = r0 - 2 * (1 + beta) * (pos != 0)
    print(f"{m}: IC {spearmanr(P[m], P.y)[0]:.3f}, Sharpe 0bp {r0.mean() / r0.std() * np.sqrt(252):.2f}, "
          f"1bp {r1.mean() / r1.std() * np.sqrt(252):.2f}")
inten = df.intensity_1550.reindex(P.index).abs()
pos = (-np.sign(df.rel_to1550.reindex(P.index))).where(inten > 10, 0); a = pos != 0
for c in [0, 1, 2]:
    r = pos * P.y - 2 * c * (1 + beta) * a
    print(f"extreme-flow rule cost {c}bp: {r[a].mean():.2f} bp/trade, Sharpe {r.mean() / r.std() * np.sqrt(252):.2f}")
