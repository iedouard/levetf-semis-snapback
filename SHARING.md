# What is shared and what is not

The project uses two licensed sources:

- **Bloomberg:** daily fund, index and turnover data, pulled from an IE University Bloomberg Terminal through the Excel add-in.
- **Alpaca:** 1-minute consolidated (SIP) bars, pulled through the Market Data API on a personal free account.

Neither licence allows the raw data, or daily series derived from it, to be redistributed. Library guidance for the Bloomberg academic terminal agreement is strict about any dissemination of extracted data. Publishing aggregated results (summary statistics, regression coefficients, model performance and figures) in academic work is standard practice. This repository therefore follows one rule: **aggregated outputs are shared, and anything at daily frequency or finer is not.** I could not review IE University's own Bloomberg agreement. If its terms are stricter, they take precedence.

## Shared (in this repository)

| Output | Content | Level |
| --- | --- | --- |
| `results/tables/T1_flow_by_year.csv` | Rebalancing trade and flow intensity by year | Yearly aggregates |
| `results/tables/T2_*.csv` to `T5_*.csv`, `results/backtest_*.csv`, `results/extensions_e2_e3.csv`, `results/high_flow_trading.csv` | Reversal shares, IC, Sharpe ratios, returns per trade, drawdowns, hit rates | Full-sample or subsample aggregates |
| `results/baseline_regressions.csv`, `results/intensity_buckets.csv` | Regression coefficients, t-statistics, bucket means | Aggregates |
| `results/ic_by_year.csv`, `results/placebo_*.csv` | Yearly IC and placebo-run IC or Sharpe | Aggregates per year or per run |
| `results/tables/shap_importance.csv` | Mean absolute SHAP value per feature | Aggregate |
| `results/tables/data_validation.csv`, `results/key_numbers.csv` | Data checks and in-text numbers | Aggregates |
| `results/*.txt` | Console logs of each step | Aggregates only |
| `figures/fig2_*.png` to `fig5_*.png` | Reversal shares, IC vs placebos, SHAP, cumulative strategy returns | Aggregates and performance results |
| `figures/fig1_flow_growth.png` | 20-day median of the estimated trade per 1% move, 2012–2026 | Smoothed derived series, shown in the manuscript; underlying daily values not shared |

## Not shared (flagged)

These files are produced by `bash run_all.sh` but are kept out of the repository.

| Output | Why not |
| --- | --- |
| `data/raw/*` (Bloomberg workbooks, Alpaca parquet files) | Raw licensed data |
| `data/processed/daily_flow.csv` | Daily fund sizes, flows, index returns and turnover derived from Bloomberg |
| `data/processed/intraday_dataset.csv`, `model_dataset.csv` | Daily prices, returns and features derived from Alpaca and Bloomberg |
| `data/derived/preds_*.csv` | Daily out-of-sample forecasts next to the realized daily SOXX/QQQ return (`y`) and, for extensions, a daily regime probability |
| `data/derived/shap_*.csv` | Daily SHAP values, which encode daily feature values (summarised in `shap_importance.csv`) |

Earlier versions of this repository included the `preds_*` and `shap_*` files under `results/`. They were removed on 7 December 2026 for the reason above.
