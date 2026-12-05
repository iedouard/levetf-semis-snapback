# Leveraged-ETF Rebalancing and the Post-Close Snapback in Semiconductors

Author: Edouard Pringault

AI for Finance capstone (Type A). Estimates the daily rebalancing trade of semiconductor
leveraged ETFs (SOXL, SOXS, USD, SSG), tests whether it moves late-day SOXX prices and whether
those moves reverse, and evaluates a LightGBM signal out of sample and after costs.

## Data
| File | Source | Content |
|---|---|---|
| `data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx` | Bloomberg (BDH) | Daily shares outstanding (unadjusted), NAV, AUM, price, volume for 4 leveraged ETFs; SOXX, SOX, ICESEMIT, DJUSSCT, VIX; SOX/ICESEMIT dollar turnover; 5-min bars since May 2026 (used only for validation) |
| `data/raw/alpaca_1min/*.parquet` | Alpaca (SIP feed, split-adjusted) | 1-minute bars 2016–2026 for SOXX, SOXL, SOXS, SPY; downloaded with `notebooks/01_download_alpaca_intraday.ipynb` |
| `data/raw/alpaca_1min_qqq/*.parquet` | Alpaca | QQQ 1-minute bars 2016–2026; `notebooks/02_download_alpaca_qqq.ipynb` |
| `data/raw/ndx/*.xlsx` | Bloomberg (BDH) | TQQQ, SQQQ, QLD, QID, PSQ fund data; NDX, QQQ, NDX turnover |

Bloomberg and Alpaca data cannot be redistributed. Every ticker, field, date range and Bloomberg setting is listed in `DATA.md`; the data are available to the course instructor on request.

## Pipeline (bash run_all.sh, about 5 minutes)
1. `build_daily_flow.py` – AUM = unadjusted shares × NAV; matches each fund to the index it tracked
   (SOXL/SOXS: SOX until Sep-2021, ICESEMIT after; USD/SSG: DJUSSCT). Rebalancing trade
   = Σ AUM(t−1)·L(L−1)·index return. Uses the funds' trading calendar; index returns that span a
   missing close (51 in ICESEMIT) are filled with SOXX's return.
2. `build_intraday_dataset.py` – one row per day (2,718 days): features observable at 15:30/15:50 ET,
   targets (15:30→close, close→next 10:00). NYSE calendar via `exchange_calendars`; early-close days
   keep return continuity but are not modelled. Official close = 16:00 bar (matches Bloomberg within ~1 bp).
3. `baseline_regressions.py` – OLS with Newey-West errors; SPY placebo.
4. `model_walkforward.py` – LightGBM, expanding-window yearly folds 2018–2026, tuned on the prior
   year only; benchmarks: LightGBM without flow features, OLS, simple rules. SHAP on test folds.
5. `backtest.py` – signals with transaction costs, Sharpe, drawdown, hit rate.
6. `robustness.py` – IC by year, block bootstrap, across-year and within-year placebos with shuffled
   leveraged-ETF size, a regime "clock" control, high-flow-only trading.
7. `extensions.py` – pre-registered extensions: flow net of creations, HMM regime feature.
8. `replication_ndx.py` – pre-registered Nasdaq-100 replication (run with CLOSE_MODE=close and =vwap).
9. `sensitivity_close.py` – closing price measured by the auction-minute VWAP (SOXX).
10. `figures.py` – figures in `figures/`.

Pre-specified tests are listed in `PREREGISTRATION.md`.

Look-ahead controls: fund size and liquidity use t−1 data only; trading decisions use information
up to 15:50 (market-on-close cutoff); every test year is predicted by a model trained on earlier years.

Data are not included (Bloomberg and Alpaca licences). To rerun, place the Bloomberg workbook in
`data/raw/` and the Alpaca parquet files in `data/raw/alpaca_1min/` (see the download notebook).
