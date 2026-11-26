# Leveraged-ETF Rebalancing and the Post-Close Snapback in Semiconductors

AI for Finance capstone (Type A). Estimates the daily rebalancing trade of semiconductor
leveraged ETFs (SOXL, SOXS, USD, SSG), tests whether it moves late-day SOXX prices and whether
those moves reverse, and evaluates a LightGBM signal out of sample and after costs.

## Data
| File | Source | Content |
|---|---|---|
| `data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx` | Bloomberg (BDH) | Daily shares outstanding (unadjusted), NAV, AUM, price, volume for 4 leveraged ETFs; SOXX, SOX, ICESEMIT, DJUSSCT, VIX; SOX/ICESEMIT dollar turnover; 5-min bars since May 2026 (used only for validation) |
| `data/raw/alpaca_1min/*.parquet` | Alpaca (SIP feed, split-adjusted) | 1-minute bars 2016–2026 for SOXX, SOXL, SOXS, SPY; downloaded with `notebooks/01_download_alpaca_intraday.ipynb` |

Bloomberg data cannot be redistributed; the workbook layout is documented in `src/build_daily_flow.py`.

## Pipeline (`./run_all.sh`)
1. `build_daily_flow.py` – AUM = unadjusted shares × NAV; matches each fund to the index it tracked
   (SOXL/SOXS: SOX until Sep-2021, ICESEMIT after; USD/SSG: DJUSSCT). Rebalancing trade
   = Σ AUM(t−1)·L(L−1)·index return.
2. `build_intraday_dataset.py` – one row per day: features observable at 15:30/15:50 ET, targets
   (15:30→close, close→next 10:00). Official close = 16:00 bar (matches Bloomberg within ~1 bp).
3. `baseline_regressions.py` – OLS with Newey-West errors; SPY placebo.
4. `model_walkforward.py` – LightGBM, expanding-window yearly folds 2018–2026, tuned on the prior
   year only; benchmarks: LightGBM without flow features, OLS, simple rules. SHAP on test folds.
5. `backtest.py` – signals with transaction costs, Sharpe, drawdown, hit rate.
6. `robustness.py` – IC by year, block bootstrap, placebo with shuffled leveraged-ETF size,
   high-flow-only trading.
7. `figures.py` – figures in `figures/`.

Look-ahead controls: fund size and liquidity use t−1 data only; trading decisions use information
up to 15:50 (market-on-close cutoff); every test year is predicted by a model trained on earlier years.
