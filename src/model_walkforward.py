"""Walk-forward machine learning test of the post-close snapback in semiconductors (SOXX).

Trade timing (realistic for a market-on-close order, MOC cutoff 15:50 ET):
  decide at 15:50 with information up to 15:50 -> enter at the official close (MOC)
  -> exit at 10:00 ET next day. Target y = log(P_next10:00 / P_close) in bp  (= y_rev).
A second, intraday strategy decides at 15:30 and holds 15:30 -> close (target y_late).

Validation: expanding window, one test year at a time (2018 ... 2026). For test year Y the model
is tuned on years < Y-1 with Y-1 as validation (early stopping picks the number of trees), then
refit on all years < Y with that setting. No information from year Y is used before predicting it.
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
SEED = 7
df = pd.read_csv("data/processed/intraday_dataset.csv", index_col=0, parse_dates=True)

# ---- features available at 15:50
df["y_mid"] = df.y_late - df.y_last10                         # 15:30 -> 15:50
df["r_to1550"] = df.r_to1530 + df.y_mid
df["intensity_1550"] = df.gamma_total * np.expm1(df.r_to1550 / 1e4) * 100 / df.turnover_20d_M * 100
df["spy_y_mid"] = df.spy_y_late - df.spy_y_last10
df["spy_r_to1550"] = df.spy_r_to1530 + df.spy_y_mid
df["rel_to1550"] = df.r_to1550 - df.spy_r_to1550              # semis vs market so far today

BASE = ["r_on", "r_first30", "r_to1530", "r_1500_1530", "y_mid", "r_to1550", "range_pos", "pullback",
        "rv_1530", "vol_ratio_1530", "vix_prev", "opex", "month_end", "dow",
        "spy_r_to1550", "spy_y_mid", "rel_to1550"]
LEV = ["intensity_1550", "lev_share", "intensity_1530"]
FEATS_SNAP = BASE + LEV
# 15:30 strategy may only use 15:30 information
BASE_1530 = ["r_on", "r_first30", "r_to1530", "r_1500_1530", "range_pos", "pullback", "rv_1530",
             "vol_ratio_1530", "vix_prev", "opex", "month_end", "dow", "spy_r_to1530"]
FEATS_LATE = BASE_1530 + ["intensity_1530", "lev_share"]

PARAMS = dict(objective="huber", alpha=60.0, learning_rate=0.02, num_leaves=8, min_child_samples=60,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              n_estimators=2000, random_state=SEED, verbose=-1)


def clip_target(y, ref):
    lo, hi = ref.quantile([0.01, 0.99])
    return y.clip(lo, hi)


def walk_forward(target, feats, years=range(2018, 2027), shap_out=None):
    preds = pd.Series(np.nan, index=df.index)
    shap_frames, n_trees = [], {}
    for Y in years:
        d = df.dropna(subset=[target])
        m_in, m_va, m_all = d[d.index.year < Y - 1], d[d.index.year == Y - 1], d[d.index.year < Y]
        # 1) tune number of trees on Y-1
        mdl = lgb.LGBMRegressor(**PARAMS)
        mdl.fit(m_in[feats], clip_target(m_in[target], m_in[target]),
                eval_set=[(m_va[feats], clip_target(m_va[target], m_in[target]))],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        nt = max(50, mdl.best_iteration_ or 50)
        n_trees[Y] = nt
        # 2) refit on all data before Y
        final = lgb.LGBMRegressor(**{**PARAMS, "n_estimators": nt})
        final.fit(m_all[feats], clip_target(m_all[target], m_all[target]))
        X_te = df.loc[df.index.year == Y, feats]
        preds.loc[X_te.index] = final.predict(X_te)
        if shap_out is not None:
            sv = shap.TreeExplainer(final).shap_values(X_te)
            shap_frames.append(pd.DataFrame(sv, index=X_te.index, columns=feats))
    if shap_out is not None:
        pd.concat(shap_frames).to_csv(shap_out, float_format="%.5g")
    return preds, n_trees


def walk_forward_ols(target, feats, years=range(2018, 2027)):
    preds = pd.Series(np.nan, index=df.index)
    for Y in years:
        tr = df[(df.index.year < Y)].dropna(subset=[target] + feats)
        te = df[df.index.year == Y].dropna(subset=feats)
        m = LinearRegression().fit(tr[feats], clip_target(tr[target], tr[target]))
        preds.loc[te.index] = m.predict(te[feats])
    return preds


def run(target, feats, base_feats, tag):
    P = pd.DataFrame(index=df.index)
    P["lgbm"], nt = walk_forward(target, feats, shap_out=f"data/derived/shap_{tag}.csv")
    P["lgbm_no_lev"], _ = walk_forward(target, base_feats)
    P["ols_all"] = walk_forward_ols(target, feats)
    simple = {"snap": ["y_mid", "r_to1550"], "snap_x": ["y_mid", "r_to1550", "rel_to1550"]}.get(tag, ["r_first30", "r_to1530"])
    P["ols_simple"] = walk_forward_ols(target, simple)
    P["y"] = df[target]
    P = P[P.index.year >= 2018].dropna(subset=["lgbm", "y"])
    P.to_csv(f"data/derived/preds_{tag}.csv", float_format="%.5g")
    print(tag, "trees per fold:", json.dumps(nt))
    return P


if __name__ == "__main__":
    snap = run("y_rev", FEATS_SNAP, BASE, "snap")
    late = run("y_late", FEATS_LATE, BASE_1530, "late")
    # Market-neutral snapback: SOXX minus beta x SPY (beta fixed on 2016-17, before any test year)
    pre = df.loc[:"2017", ["y_rev", "spy_y_rev"]].dropna()
    beta = np.polyfit(pre.spy_y_rev, pre.y_rev, 1)[0]
    df["y_rev_x"] = df.y_rev - beta * df.spy_y_rev
    print("hedge beta", round(beta, 2))
    run("y_rev_x", FEATS_SNAP, BASE, "snap_x")
    df.to_csv("data/processed/model_dataset.csv", float_format="%.6g")
