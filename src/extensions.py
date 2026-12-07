"""Pre-specified extensions E2 and E3 (see PREREGISTRATION.md), semiconductor sample.

E2  Net flow: add the expected creation-driven trade, L x net creations of day t-1 (Bloomberg's
    shares outstanding on date t include that day's creations), to the rebalancing estimate.
E3  Regime: a two-state Gaussian HMM on log realized volatility (to 15:30) and log VIX (previous close),
    fitted each walk-forward year on training years only. The feature is the FILTERED probability of
    the high-volatility state (forward algorithm only, so no look-ahead), added to the flow model.
Both use the market-neutral snapback target and the same LightGBM settings and folds as the main study.
"""
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, spearmanr

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import model_walkforward as mw  # noqa: E402

RAW = "data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx"
FUNDS = {"SOXL": 3, "SOXS": -3, "USD": 2, "SSG": -2}
df = mw.df
pre = df.loc[:"2017", ["y_rev", "spy_y_rev"]].dropna()
BETA = np.polyfit(pre.spy_y_rev, pre.y_rev, 1)[0]
df["y_rev_x"] = df.y_rev - BETA * df.spy_y_rev
YEARS = range(2018, 2027)
ic = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]


def sheet(name):
    d = pd.read_excel(RAW, sheet_name=name, header=0, skiprows=[1]).replace("#N/A N/A", np.nan)
    d = d.rename(columns={d.columns[0]: "date"}).dropna(subset=["date"]).set_index("date")
    return d.apply(pd.to_numeric, errors="coerce")


# ---------------- E2: net flow
cr_total = None
for f, L in FUNDS.items():
    d = sheet(f)
    jump = d.EQY_SH_OUT / d.EQY_SH_OUT.shift()
    cr = (d.EQY_SH_OUT.diff() * d.FUND_NET_ASSET_VAL).where((jump < 1.8) & (jump > 0.55))  # $M, split days out
    x = (L * cr).fillna(0)
    cr_total = x if cr_total is None else cr_total.add(x, fill_value=0)
exp_cr = cr_total.shift(1).reindex(df.index)                    # yesterday's creation trade = today's proxy
turn = df.gamma_total / df.lev_share * 100                       # recover turnover_20d_M ($M)
for t in ["1530", "1550"]:
    df[f"net_intensity_{t}"] = df[f"intensity_{t}"] + exp_cr / turn * 100
FEATS_NET = mw.BASE + ["net_intensity_1550", "lev_share", "net_intensity_1530"]


# ---------------- E3: regime probability
def filtered_high_prob(model, X):
    """Forward-filtered P(high-vol state | data up to t) for each row of X."""
    k = model.n_components
    ll = np.column_stack([multivariate_normal(model.means_[s], model.covars_[s]).logpdf(X) for s in range(k)])
    logA = np.log(model.transmat_)
    alpha = np.log(model.startprob_) + ll[0]
    out = [alpha - logsumexp(alpha)]
    for t in range(1, len(X)):
        alpha = logsumexp(out[-1][:, None] + logA, axis=0) + ll[t]
        out.append(alpha - logsumexp(alpha))
    post = np.exp(np.array(out))
    high = int(np.argmax(model.means_[:, 1]))                     # state with the higher VIX mean
    return post[:, high]


obs = pd.DataFrame({"lrv": np.log(df.rv_1530.clip(lower=1)), "lvix": np.log(df.vix_prev)}).ffill()


def walk_forward_custom(target, feats, extra=None):
    """Same folds and LightGBM settings as model_walkforward.walk_forward; `extra(Y)` returns
    fold-specific feature columns computed from training data only."""
    preds = pd.Series(np.nan, index=df.index)
    for Y in YEARS:
        d = df.copy()
        if extra is not None:
            for k, v in extra(Y).items():
                d[k] = v
        d = d.dropna(subset=[target])
        m_in, m_va, m_all = d[d.index.year < Y - 1], d[d.index.year == Y - 1], d[d.index.year < Y]
        mdl = lgb.LGBMRegressor(**mw.PARAMS)
        mdl.fit(m_in[feats], mw.clip_target(m_in[target], m_in[target]),
                eval_set=[(m_va[feats], mw.clip_target(m_va[target], m_in[target]))],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        nt = max(50, mdl.best_iteration_ or 50)
        final = lgb.LGBMRegressor(**{**mw.PARAMS, "n_estimators": nt})
        final.fit(m_all[feats], mw.clip_target(m_all[target], m_all[target]))
        te = d.index.year == Y
        full = df.copy()
        if extra is not None:
            for k, v in extra(Y).items():
                full[k] = v
        X_te = full.loc[full.index.year == Y, feats]
        preds.loc[X_te.index] = final.predict(X_te)
    return preds


regime_cache = {}


def regime_feature(Y):
    if Y not in regime_cache:
        train = obs[obs.index.year < Y].dropna()
        hmm = GaussianHMM(n_components=2, covariance_type="full", n_iter=200, random_state=mw.SEED)
        hmm.fit(train.values)
        upto = obs[obs.index.year <= Y].dropna()
        p = pd.Series(filtered_high_prob(hmm, upto.values), index=upto.index)
        regime_cache[Y] = {"p_high": p.reindex(df.index)}
    return regime_cache[Y]


def stats(pred, y, mask=None):
    if mask is not None:
        pred, y = pred[mask], y[mask]
    pos = np.sign(pred)
    out = {"n": int(len(y)), "IC": round(ic(pred, y), 3)}
    for c in [0, 1]:
        r = pos * y - 2 * c * (1 + BETA) * (pos != 0)
        out[f"Sharpe {c}bp"] = round(r.mean() / r.std() * np.sqrt(252), 2)
    out["gross bp"] = round((pos * y).mean(), 2)
    return out


if __name__ == "__main__":
    P = pd.read_csv("data/derived/preds_snap_x.csv", index_col=0, parse_dates=True)
    y = P.y
    print(f"beta {BETA:.2f}; corr(L x creations_t, rebalancing_t) = "
          f"{cr_total.reindex(df.index).corr(df.flow_total):.2f}; autocorr of creations = {cr_total.autocorr(1):.2f}")
    res = {}
    res["Main: with gross flow"] = P.lgbm
    res["Main: without flow"] = P.lgbm_no_lev
    res["E2: with net flow"] = mw.walk_forward("y_rev_x", FEATS_NET)[0].reindex(P.index)
    res["E3: gross flow + regime"] = walk_forward_custom("y_rev_x", mw.FEATS_SNAP + ["p_high"], regime_feature).reindex(P.index)
    res["E3: no flow + regime"] = walk_forward_custom("y_rev_x", mw.BASE + ["p_high"], regime_feature).reindex(P.index)
    # out-of-sample regime label for evaluation: filtered prob from each year's own training-only HMM
    p_oos = pd.concat([regime_feature(Y)["p_high"][lambda s: s.index.year == Y] for Y in YEARS]).reindex(P.index)
    high = p_oos > 0.5
    rows = []
    for k, v in res.items():
        rows.append({"model": k, "sample": "all days", **stats(v, y)})
        rows.append({"model": k, "sample": "high-vol state", **stats(v, y, high)})
        rows.append({"model": k, "sample": "calm state", **stats(v, y, ~high)})
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"\nHigh-volatility state (out of sample): {high.mean():.0%} of days")
    print(tab.to_string(index=False))
    tab.to_csv("results/extensions_e2_e3.csv", index=False)
    pd.DataFrame(res).assign(y=y, p_high=p_oos).to_csv("data/derived/preds_extensions.csv", float_format="%.5g")


def block_bootstrap_sharpe_diff(pa, pb, y, n=2000, seed=11):
    """Monthly block bootstrap of the difference in gross annualised Sharpe between two signals."""
    rng = np.random.default_rng(seed)
    ra, rb = np.sign(pa) * y, np.sign(pb) * y
    months = y.index.to_period("M"); blocks = [np.where(months == m)[0] for m in months.unique()]
    sh = lambda r: r.mean() / r.std() * np.sqrt(252)
    d = []
    for _ in range(n):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        d.append(sh(ra.iloc[idx]) - sh(rb.iloc[idx]))
    d = np.array(d)
    return sh(ra) - sh(rb), np.quantile(d, 0.05), np.quantile(d, 0.95), (d <= 0).mean()


if __name__ == "__main__":
    E = pd.read_csv("data/derived/preds_extensions.csv", index_col=0, parse_dates=True)
    for a, b in [("E2: with net flow", "Main: with gross flow"), ("E2: with net flow", "Main: without flow")]:
        d0, lo, hi, p = block_bootstrap_sharpe_diff(E[a], E[b], E.y)
        print(f"Sharpe difference {a} minus {b}: {d0:+.2f}, 90% CI [{lo:+.2f}, {hi:+.2f}], P(<=0) = {p:.3f}")
    # E2 within-year placebo: shuffle the creation proxy within each year (keeps its level), 40 runs
    rng = np.random.default_rng(5); pl = []
    base_cr = exp_cr.copy(); yrs = df.index.year
    for k in range(40):
        s = base_cr.copy()
        for yv in np.unique(yrs):
            pos_y = np.where(yrs == yv)[0]; s.iloc[pos_y] = rng.permutation(base_cr.values[pos_y])
        for t in ["1530", "1550"]:
            df[f"net_intensity_{t}"] = df[f"intensity_{t}"] + s / turn * 100
        pr = mw.walk_forward("y_rev_x", FEATS_NET)[0].reindex(E.index)
        r = np.sign(pr) * E.y; pl.append(r.mean() / r.std() * np.sqrt(252))
    real = (np.sign(E["E2: with net flow"]) * E.y); real = real.mean() / real.std() * np.sqrt(252)
    pl = np.array(pl)
    print(f"E2 placebo (creation proxy shuffled within year, 40 runs): gross Sharpe mean {pl.mean():.2f}, "
          f"95th pct {np.quantile(pl, .95):.2f}; real {real:.2f}; share >= real {(pl >= real).mean():.3f}")
    pd.Series(pl).to_csv("results/placebo_e2_sharpe.csv")
