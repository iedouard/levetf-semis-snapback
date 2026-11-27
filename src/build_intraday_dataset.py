"""Build one row per trading day with features observable at 15:30 ET and future-return targets.

Inputs : data/raw/alpaca_1min/*.parquet  (1-min bars, split-adjusted, UTC timestamps)
         data/processed/daily_flow.csv   (gamma_total and turnover use only t-1 information)
Output : data/processed/intraday_dataset.csv

Conventions
- A 1-min bar stamped hh:mm covers [hh:mm, hh:mm+1). The price "at 15:30" is the close of the
  last bar starting before 15:30. The official close is the close of the last bar starting at or
  before 16:00 (the 16:00 bar contains the closing auction print; matches Bloomberg within ~1bp).
- All returns are log returns in basis points.
- Sessions follow the NYSE calendar (exchange_calendars). Early-close days (13:00) are kept only
  so that the previous close and next open stay correct across them; they are not modelled.
"""
import glob
import numpy as np
import pandas as pd
import exchange_calendars as xc

import os
RAW = "data/raw/alpaca_1min"
RAW_DIRS = {"QQQ": "data/raw/alpaca_1min_qqq"}           # other symbols live in RAW
FLOW = "data/processed/daily_flow.csv"
OUT = "data/processed/intraday_dataset.csv"
# Close definition: "close" = last trade of the closing-auction minute (pre-specified, main study);
# "vwap" = volume-weighted price of that minute, dominated by the auction print (sensitivity check).
CLOSE_MODE = os.environ.get("CLOSE_MODE", "close")


def load(sym):
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{RAW_DIRS.get(sym, RAW)}/{sym}_*.parquet")))
    df["t"] = df["timestamp"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    df = df.drop_duplicates("t").set_index("t").sort_index()
    m = df.index.hour * 60 + df.index.minute
    return df[(m >= 570) & (m <= 960)]          # 09:30 .. 16:00 bar inclusive


def price_before(day_bars, hhmm):
    """Close of the last bar starting strictly before hh:mm (minutes since midnight)."""
    m = day_bars.index.hour * 60 + day_bars.index.minute
    sel = day_bars.close[m < hhmm]
    return sel.iloc[-1] if len(sel) else np.nan


def auction_close(b):
    """Official-close proxy from the bars of one session (last bar = the closing-auction minute)."""
    last = b.iloc[-1]
    if CLOSE_MODE == "vwap" and pd.notna(last.get("vwap", np.nan)):
        return last["vwap"]
    return last["close"]


def sessions():
    """NYSE sessions with their official close (16:00, or 13:00 on early-close days)."""
    s = xc.get_calendar("XNYS").schedule.loc["2016-01-04":"2026-11-24"]
    close = s["close"].dt.tz_convert("America/New_York")
    return pd.Series((close.dt.hour * 60 + close.dt.minute).values, index=s.index.date)


def daily_features(sym):
    bars = load(sym)
    close_min = sessions()
    rows = []
    for day, b in bars.groupby(bars.index.date):
        if day not in close_min.index:            # not an NYSE session (e.g. 2018-12-05)
            continue
        cm = close_min[day]
        m = b.index.hour * 60 + b.index.minute
        b, m = b[m <= cm], m[m <= cm]              # regular session only, incl. the closing-auction bar
        if cm < 960:                              # early close: keep its open/close for continuity only
            rows.append(dict(date=pd.Timestamp(day), open=b.open.iloc[0], p1000=price_before(b, 600),
                             close=auction_close(b), half=True))
            continue
        pre = b[m < 930]                          # bars observable at 15:30
        r5 = np.log(pre.close.resample("5min").last().dropna()).diff().dropna()
        rows.append(dict(
            date=pd.Timestamp(day),
            open=b.open.iloc[0],
            p1000=price_before(b, 600),
            p1500=price_before(b, 900),
            p1530=price_before(b, 930),
            p1550=price_before(b, 950),
            close=auction_close(b),
            hi_1530=pre.high.max(), lo_1530=pre.low.min(),
            rv_1530=np.sqrt((r5 ** 2).sum()) * 1e4,
            vol_1530=pre.volume.sum(),
            vol_last30=b.volume[m >= 930].sum(),
        ))
    d = pd.DataFrame(rows).set_index("date")
    lg = lambda a, b: np.log(a / b) * 1e4
    prev_close = d.close.shift(1)
    out = pd.DataFrame(index=d.index)
    # --- features (known at 15:30 on day t)
    out["r_on"] = lg(d.open, prev_close)                     # overnight gap into today
    out["r_first30"] = lg(d.p1000, prev_close)               # Gao et al. (2018): prev close -> 10:00
    out["r_to1530"] = lg(d.p1530, prev_close)                # return so far (drives the rebalance)
    out["r_1500_1530"] = lg(d.p1530, d.p1500)
    rng = (d.hi_1530 - d.lo_1530).replace(0, np.nan)
    out["range_pos"] = (d.p1530 - d.lo_1530) / rng           # 1 = at high of day, 0 = at low
    out["pullback"] = np.where(out.r_to1530 >= 0,            # distance back from the extreme in the
                               lg(d.p1530, d.hi_1530),       # direction of the day's move (<=0 = retreat)
                               -lg(d.p1530, d.lo_1530))
    out["rv_1530"] = d.rv_1530
    out["vol_ratio_1530"] = d.vol_1530 / d.vol_1530.rolling(20, min_periods=10).median().shift(1)
    # --- targets (future relative to 15:30)
    out["y_late"] = lg(d.close, d.p1530)                     # 15:30 -> official close
    out["y_last10"] = lg(d.close, d.p1550)
    out["y_overnight"] = lg(d.open.shift(-1), d.close)       # close -> next open
    out["y_next30"] = lg(d.p1000.shift(-1), d.open.shift(-1))  # next open -> 10:00
    out["y_rev"] = out.y_overnight + out.y_next30            # close -> next 10:00
    out["close"] = d.close
    out["vol_last30_share"] = d.vol_last30 / (d.vol_1530 + d.vol_last30)
    return out


def assemble(sym, flow):
    """Join the traded ETF's daily features, SPY's, and a daily flow table into one modelling table."""
    base = daily_features(sym)
    spy = daily_features("SPY").add_prefix("spy_")
    df = base.join(spy, how="inner").join(
        flow[["gamma_total", "turnover_20d_M", "flow_total", "vix"]], how="left")
    df["vix_prev"] = df.pop("vix").shift(1)
    # Estimated rebalancing demand implied at 15:30 ($M): gamma ($M per 1%) x return so far (%)
    df["flow_1530"] = df.gamma_total * (np.expm1(df.r_to1530 / 1e4) * 100)
    df["lev_share"] = df.gamma_total / df.turnover_20d_M * 100     # $ per 1% move, % of daily turnover
    df["intensity_1530"] = df.flow_1530 / df.turnover_20d_M * 100  # % of typical daily $ volume
    # calendar
    idx = df.index
    df["opex"] = ((idx.weekday == 4) & (idx.day >= 15) & (idx.day <= 21)).astype(int)
    df["month_end"] = (idx.to_series().groupby([idx.year, idx.month]).transform("max") == idx).astype(int)
    df["dow"] = idx.weekday
    return df.dropna(subset=["r_to1530", "y_late", "gamma_total"])


def main():
    flow = pd.read_csv(FLOW, index_col=0, parse_dates=True)
    df = assemble("SOXX", flow)
    df.to_csv(OUT, float_format="%.6g")
    print(df.shape, df.index.min().date(), df.index.max().date())
    print(df[["r_to1530", "y_late", "y_overnight", "intensity_1530", "lev_share"]].describe().round(2))


if __name__ == "__main__":
    main()
