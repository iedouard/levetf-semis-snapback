# Leveraged-ETF Rebalancing and the Post-Close Snapback in Semiconductors

Author: Edouard Pringault · IE University, MiF AG-1 · AI for Finance capstone (Type A)

Estimates the daily rebalancing trade of semiconductor leveraged ETFs (SOXL, SOXS, USD, SSG), tests
whether it moves late-day SOXX prices and whether those moves reverse, and evaluates a LightGBM
signal out of sample and after costs, with a pre-registered Nasdaq-100 replication.

| Where to look | What it contains |
|---|---|
| `results/`, `results/tables/` | Every aggregated result, table and log reported in the manuscript (no raw data) |
| `figures/` | The five manuscript figures |
| `RESULTS_MAP.md` | Every number, table and figure in the manuscript → output file → script |
| `SHARING.md` | What is shared, what is not (licences), and why |
| `DATA.md` | Exact Bloomberg and Alpaca pulls needed to rebuild the raw data |
| `PREREGISTRATION.md` | Tests specified before they were run, and the deviation log |

## Reproducing the results

### 1. Environment

Tested on Python 3.13 (Linux and macOS). From the repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt   # exact versions used for the reported results
# (requirements.txt lists minimum versions if the pinned ones are unavailable on your platform)
```

`run_all.sh` calls `python`; inside the activated environment this is the venv's Python.

### 2. Raw data

The raw data are licensed and not included (see `SHARING.md`). With Bloomberg Terminal and Alpaca
access, rebuild them exactly as described in `DATA.md` and place them as follows:

```
data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx   # Bloomberg, one sheet per ticker (DATA.md §1)
data/raw/ndx/{TQQQ,SQQQ,QLD,QID,PSQ,NDX,QQQ,NDX_TURNOVER}.xlsx
data/raw/alpaca_1min/{SOXX,SOXL,SOXS,SPY}_{2016..2026}.parquet   # notebooks/01_download_alpaca_intraday.ipynb
data/raw/alpaca_1min_qqq/QQQ_{2016..2026}.parquet                # notebooks/02_download_alpaca_qqq.ipynb
```

The download notebooks need `pip install alpaca-py` and an Alpaca API key pair (free account),
which they ask for at run time (nothing is stored).

### 3. Run

```bash
bash run_all.sh
```

About 5 minutes on a laptop; fully deterministic (fixed seeds). It runs every step from raw data
to the final tables and figures and overwrites `results/`, `results/tables/` and `figures/`, so
a fresh run can be compared file by file with the committed outputs: every CSV and TXT file is
byte-identical (checked on a fresh clone on 7 December 2026); the PNG figures can differ by a few
pixels in text width depending on the installed font renderer. Intermediate daily files go to
`data/processed/` and `data/derived/`, which are not shared.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `src/build_daily_flow.py` – fund size = unadjusted shares × NAV; each fund matched to the index it tracked (SOXL/SOXS: SOX until Sep 2021, ICESEMIT after; USD/SSG: DJUSSCT); rebalancing trade = Σ AUM(t−1)·L(L−1)·index return; index returns spanning a missing close are filled with SOXX | `data/processed/daily_flow.csv` |
| 2 | `src/build_intraday_dataset.py` – one row per day (2,718 days), features observable at 15:30/15:50 ET, targets 15:30→close and close→next 10:00; NYSE calendar; early-close days kept only for return continuity | `data/processed/intraday_dataset.csv` |
| 3 | `src/baseline_regressions.py` – OLS, Newey-West (5 lags); SPY placebo | `results/baseline_regressions.csv`, `intensity_buckets.csv` |
| 4 | `src/model_walkforward.py` – LightGBM, expanding-window yearly folds 2018–2026, trees tuned on the prior year; benchmarks without flow features, OLS; SHAP on test folds | `data/derived/preds_*.csv`, `shap_*.csv` |
| 5 | `src/backtest.py` – signals with costs, Sharpe, drawdown, hit rate | `results/backtest_{snap,late}.csv` |
| 6 | `src/robustness.py` – IC by year, monthly block bootstrap, across- and within-year placebos, clock test, high-flow trading | `results/robustness.txt`, `ic_by_year.csv`, `placebo_*.csv`, `high_flow_trading.csv` |
| 7 | `src/extensions.py` – pre-registered: flow net of creations, HMM regime | `results/extensions.txt`, `extensions_e2_e3.csv`, `placebo_e2_sharpe.csv` |
| 8 | `src/replication_ndx.py` – pre-registered Nasdaq-100 replication (CLOSE_MODE=close and vwap) | `results/replication_ndx_{close,vwap}.txt` |
| 9 | `src/sensitivity_close.py` – close measured by the auction-minute VWAP | `results/sensitivity_close_soxx.txt` |
| 10 | `src/manuscript_tables.py` – all manuscript tables and remaining in-text numbers, data validation, SHAP summary | `results/tables/*.csv`, `results/key_numbers.csv` |
| 11 | `src/figures.py` – Figures 1–5 | `figures/*.png` |

Look-ahead controls: fund size and liquidity use t−1 data only; trading decisions use information up
to 15:50 (market-on-close cutoff); target winsorization uses training data only; every test year is
predicted by a model trained on earlier years.
