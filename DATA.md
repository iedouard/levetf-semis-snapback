# Data

The raw data are licensed (Bloomberg, Alpaca) and are not included in this repository (see
`SHARING.md`). This file lists exactly what was pulled, so the dataset can be rebuilt by anyone
with the same access.

Place the files as follows before running `bash run_all.sh`:

```
data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx   # Bloomberg, semiconductors (one sheet per ticker)
data/raw/ndx/*.xlsx                                        # Bloomberg, Nasdaq-100 (one file per ticker)
data/raw/alpaca_1min/*.parquet                             # Alpaca, SOXX, SOXL, SOXS, SPY
data/raw/alpaca_1min_qqq/*.parquet                         # Alpaca, QQQ
```

## 1. Bloomberg (Excel add-in, `BDH`)

Every daily sheet has the same layout: **A1** = ticker, **B1…** = field names, row 2 = Bloomberg
labels (skipped by the code), data from **A3** (dates in column A). All pulls run from
**1 January 2012 to 25 November 2026** (semiconductors) or **27 November 2026** (Nasdaq-100); the
code drops the last, incomplete day.

**Fund sheets** use unadjusted share counts and NAV, so that shares × NAV gives each day's actual
fund size through reverse splits:

```
=BDH(A1,B1:F1,DATE(2012,1,1),TODAY(),"Days=T","CshAdjNormal=N","CshAdjAbnormal=N","CapChg=N")
```

**Index and ETF sheets** use the plain call:

```
=BDH(A1,B1:F1,DATE(2012,1,1),TODAY(),"Days=T")
```

| File / sheet | A1 ticker | Fields (B1 onwards) | Settings |
| --- | --- | --- | --- |
| SOXL, SOXS, USD, SSG | `SOXL US Equity` etc. | `EQY_SH_OUT` `FUND_NET_ASSET_VAL` `FUND_TOTAL_ASSETS` `PX_LAST` `PX_VOLUME` | unadjusted |
| SOXX, SOX, ICESEMIT, DJUSSCT, VIX | `SOXX US Equity`, `SOX Index`, `ICESEMIT Index`, `DJUSSCT Index`, `VIX Index` | `PX_OPEN` `PX_HIGH` `PX_LOW` `PX_LAST` `PX_VOLUME` | plain (ICESEMIT starts 21 Sep 2012) |
| TURNOVER | `SOX Index` (A–B), `ICESEMIT Index` (D–E) | `TURNOVER` (USD thousands) | plain |
| SOXX_5MIN, SOXL_5MIN, SOX_5MIN | `SOXX US Equity` etc. | `LAST_PRICE`, 5-minute bars, Madrid time | `"BarTp=T","BarSz=5"`, 26 May – 24 Nov 2026; validation only |
| SOXX_5MIN_VOL | `SOXX US Equity` | `VOLUME`, 5-minute bars | as above; validation only |
| ndx/TQQQ, SQQQ, QLD, QID, PSQ | `TQQQ US Equity` etc. | as the fund sheets above | unadjusted |
| ndx/NDX, ndx/QQQ | `NDX Index`, `QQQ US Equity` | `PX_OPEN` `PX_HIGH` `PX_LOW` `PX_LAST` `PX_VOLUME` | plain |
| ndx/NDX_TURNOVER | `NDX Index` | `TURNOVER` (USD thousands) | plain |

Leverage used in the code: SOXL +3, SOXS −3, USD +2, SSG −2, TQQQ +3, SQQQ −3, QLD +2, QID −2, PSQ −1.
Index tracked (confirmed with `DES` and from NAV returns): SOXL/SOXS – PHLX SOX until September 2021,
ICE Semiconductor (ICESEMIT) afterwards; USD/SSG – Dow Jones U.S. Semiconductors (DJUSSCT);
Nasdaq-100 funds – NDX.

## 2. Alpaca (Market Data API, free plan)

Downloaded with `notebooks/01_download_alpaca_intraday.ipynb` (SOXX, SOXL, SOXS, SPY) and
`notebooks/02_download_alpaca_qqq.ipynb` (QQQ): 1-minute bars, consolidated SIP feed,
split-adjusted, 1 January 2016 – 24 November 2026, one parquet file per symbol and year with columns
`symbol, timestamp (UTC), open, high, low, close, volume, trade_count, vwap`.

## 3. Checks run on the data

All checks below are recomputed by `src/manuscript_tables.py` into `results/tables/data_validation.csv`.

- Shares × NAV matches Bloomberg's `FUND_TOTAL_ASSETS` on the median day (ratio 1.000).
- Median absolute tracking error after index matching: 0.4–5.8 bp per fund and year.
- ICESEMIT: 51 missing closes in the sheet, 2 of them on fund trading days (filled from SOXX).
- 2,740 Alpaca sessions per symbol, equal to the NYSE calendar; no duplicate bars or non-positive prices.
- SOXX close (16:00 bar) vs Bloomberg close: median absolute difference 0.8 bp; daily return correlation 0.998;
  5-minute return correlation 0.986 over the May–November 2026 overlap.
