"""Figures for the manuscript and presentation (static PNG, light background)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2,
})
OUT = "figures"


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---- Fig 1: growth of the forced rebalancing trade (two panels, no dual axis)
flow = pd.read_csv("data/processed/daily_flow.csv", index_col=0, parse_dates=True)
g = flow.gamma_total.rolling(20).median() / 1e3
share = (flow.gamma_total / flow.turnover_20d_M * 100).rolling(20).median()
fig, ax = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True)
ax[0].plot(g.index, g, color=BLUE)
ax[0].set_title("Leveraged-ETF rebalancing trade per 1% move in semiconductors")
ax[0].set_ylabel("$ billion per 1% move")
ax[1].plot(share.index, share, color=BLUE)
ax[1].set_title("…as a share of Bloomberg-reported dollar turnover of SOX stocks (likely an upper bound)", fontsize=11)
ax[1].set_ylabel("% of reported turnover")
for a in ax:
    a.axvspan(pd.Timestamp("2016-01-01"), pd.Timestamp("2026-11-24"), color="#f3f3f3", zorder=0, lw=0)
ax[1].text(pd.Timestamp("2016-03-01"), share.max() * 0.92, "intraday test sample (2016–2026)", color=INK2, fontsize=9)
ax[1].set_xlim(flow.index.min(), flow.index.max())
fig.text(0, -0.02, "Funds: SOXL (+3x), SOXS (−3x), USD (+2x), SSG (−2x). Trade = Σ AUM(t−1)·L(L−1)·1%. "
         "20-day median. Source: Bloomberg.", color=INK2, fontsize=8)
fig.tight_layout()
save(fig, "fig1_flow_growth")

# ---- Fig 2: snapback of the late-day move, by period
d = pd.read_csv("data/processed/model_dataset.csv", index_col=0, parse_dates=True)
periods = {"2016–19": ("2016", "2019"), "2020–21": ("2020", "2021"), "2022–26": ("2022", "2026")}
coef, se = [], []
for a, b in periods.values():
    r = smf.ols("y_rev ~ y_late", d.loc[a:b]).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    coef.append(-100 * r.params.y_late); se.append(100 * r.bse.y_late)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
x = np.arange(3)
ax.bar(x, coef, width=0.5, color=BLUE, zorder=2)
ax.errorbar(x, coef, yerr=1.96 * np.array(se), fmt="none", ecolor=INK2, capsize=4, lw=1, zorder=3)
for i, c in enumerate(coef):
    ax.text(i + 0.29, c, f"{c:.0f}%", va="center", color=INK, fontsize=10)
ax.set_xticks(x, list(periods)); ax.grid(axis="x", visible=False)
ax.set_ylabel("% of 15:30–close move reversed\nby 10:00 next day")
ax.set_title("The move into the close snaps back – but only since 2020")
ax.axhline(0, color=INK2, lw=0.8)
fig.text(0, -0.04, "SOXX. Slope of (close→next 10:00) on (15:30→close) return, sign flipped. Bars: 95% CI, Newey-West.",
         color=INK2, fontsize=8)
save(fig, "fig2_snapback_by_period")

# ---- Fig 3 (key chart): predictive power with vs without leveraged-ETF features, vs two placebos
P = pd.read_csv("data/derived/preds_snap_x.csv", index_col=0, parse_dates=True)
from scipy.stats import spearmanr
ic_lev = spearmanr(P.lgbm, P.y)[0]; ic_no = spearmanr(P.lgbm_no_lev, P.y)[0]
plac = pd.read_csv("results/placebo_ic.csv", index_col=0).iloc[:, 0]
plac_w = pd.read_csv("results/placebo_within_year_ic.csv", index_col=0).iloc[:, 0]
pre = d.loc[:"2017", ["y_rev", "spy_y_rev"]].dropna()
beta = np.polyfit(pre.spy_y_rev, pre.y_rev, 1)[0]
fig, ax = plt.subplots(figsize=(7.4, 4))
bins = np.linspace(min(plac.min(), plac_w.min(), ic_no) - 0.002, max(plac.max(), plac_w.max(), ic_lev) + 0.002, 22)
ax.hist(plac, bins=bins, color="#c8c8c8", edgecolor=SURF, zorder=2, label="placebo: fund size shuffled across years")
ax.hist(plac_w, bins=bins, color=BLUE, alpha=0.55, edgecolor=SURF, zorder=2, label="placebo: fund size shuffled within each year")
ax.axvline(ic_no, color=INK2, lw=2, ls="--", zorder=3)
ax.axvline(ic_lev, color=ORANGE, lw=2.5, zorder=3)
top = ax.get_ylim()[1] * 1.25; ax.set_ylim(0, top)
ax.text(ic_no, top * 0.98, f" without flow\n features\n IC {ic_no:.3f}", color=INK2, va="top", ha="right", fontsize=9)
ax.text(ic_lev, top * 0.98, f" with flow\n features\n IC {ic_lev:.3f}", color=INK, va="top", fontsize=9, weight="bold")
ax.set_xlabel("Out-of-sample information coefficient (Spearman), 2018–2026")
ax.set_ylabel("placebo runs"); ax.grid(axis="x", visible=False)
ax.set_title("Flow features add some predictive power – mostly via fund size, not daily flow")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1, fontsize=8.5, labelcolor=INK2)
beat_x = int((plac < ic_lev).sum()); beat_w = int((plac_w < ic_lev).sum())
fig.text(0, -0.2, f"LightGBM, walk-forward. Target: SOXX − {beta:.2f}×SPY return, close → next 10:00. Real model beats "
         f"{beat_x} of {len(plac)} across-year and {beat_w} of {len(plac_w)} within-year placebos.", color=INK2, fontsize=8)
save(fig, "fig3_ic_vs_placebo")

# ---- Fig 4: SHAP importance
s = pd.read_csv("data/derived/shap_snap_x.csv", index_col=0)
labels = {"intensity_1530": "flow intensity at 15:30", "lev_share": "leveraged-ETF size / liquidity",
          "vol_ratio_1530": "relative volume today", "intensity_1550": "flow intensity at 15:50",
          "spy_r_to1550": "S&P 500 return today", "vix_prev": "VIX (previous close)", "rv_1530": "realized volatility",
          "r_on": "overnight gap", "rel_to1550": "semis vs S&P 500 today", "y_mid": "return 15:30–15:50",
          "spy_y_mid": "S&P 500 return 15:30–15:50", "r_to1550": "semis return today", "pullback": "pullback from extreme",
          "range_pos": "position in day's range", "r_first30": "first-half-hour return", "dow": "day of week",
          "r_1500_1530": "return 15:00–15:30", "r_to1530": "semis return to 15:30", "opex": "options expiry",
          "month_end": "month end"}
imp = s.abs().mean().sort_values().tail(10)
lev = {"intensity_1530", "lev_share", "intensity_1550"}
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([labels.get(k, k) for k in imp.index], imp.values, height=0.6,
        color=[ORANGE if k in lev else "#bdbdbd" for k in imp.index], zorder=2)
ax.set_xlabel("mean |SHAP value| (bp of predicted return)"); ax.grid(axis="y", visible=False)
ax.set_title("What drives the snapback prediction")
ax.text(imp.values.max() * 0.98, 0.1, "orange = leveraged-ETF features", ha="right", color=INK2, fontsize=9)
fig.text(0, -0.03, "SHAP values on out-of-sample predictions, all walk-forward folds 2018–2026.", color=INK2, fontsize=8)
save(fig, "fig4_shap")

# ---- Fig 5: cumulative return of the market-neutral strategy, net of costs
pos_l = np.sign(P.lgbm); pos_n = np.sign(P.lgbm_no_lev)
inten = d.intensity_1550.reindex(P.index).abs()
pos_hf = pos_l.where(inten > 10, 0)
c = 0.5
net = lambda pos: (pos * P.y - 2 * c * (1 + beta) * (pos != 0)).cumsum() / 100
fig, ax = plt.subplots(figsize=(8, 4))
for pos, col, lab in [(pos_l, ORANGE, "with flow features, every day"),
                      (pos_hf, BLUE, "with flow features, only |intensity| > 10%"),
                      (pos_n, GRAY, "without flow features, every day")]:
    cr = net(pos); ax.plot(cr.index, cr, color=col, lw=2 if col != GRAY else 1.6)
    ax.text(cr.index[-1], cr.iloc[-1], "  " + lab, color=INK, fontsize=8.5, va="center", clip_on=False)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_ylabel("cumulative return, % (sum of daily bp)")
ax.set_title("Market-neutral snapback strategy, net of 0.5 bp per side on both legs")
ax.set_xlim(P.index.min(), P.index.max())
fig.text(0, -0.03, f"Long/short SOXX hedged with {beta:.2f}× SPY; enter at close, exit 10:00 next day. Out of sample 2018–2026. "
         "The 10% threshold was chosen after seeing results.",
         color=INK2, fontsize=8)
save(fig, "fig5_equity_curves")
print("saved figures")
