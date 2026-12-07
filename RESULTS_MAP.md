# Results map: manuscript → output file → script

Every number, table and figure in the manuscript is written to a file by the pipeline (`bash run_all.sh`).
Paths are relative to the repository root. Files named without a folder (`T*`, `data_validation.csv`, `shap_importance.csv`) are in `results/tables/`.

| Manuscript item | Output file | Script |
| --- | --- | --- |
| **Abstract** – trade grew from ~$10M to $1.2bn per 1% move | `T1_flow_by_year.csv`; `results/key_numbers.csv` | `manuscript_tables.py` |
| Abstract – 44–56% reversed since 2020, 13% before | `T2_reversal_by_period.csv` | `manuscript_tables.py` (also Figure 2) |
| Abstract – IC 0.050 vs 0.035, 90% CI [0.000, 0.030], 30 of 40 within-year placebos, 2,218 days | `results/robustness.txt`; `T4_market_neutral.csv`; `results/key_numbers.csv` | `robustness.py`, `manuscript_tables.py` |
| **§2.1** data table | `DATA.md` (pull specification) | – |
| **§2.2** nine SOXS reverse splits; shares × NAV = total assets on median day; total assets monthly before mid-2014 (SOXL/SOXS); tracking error 1 → 18 bp (SOX) and 0.8 bp (ICESEMIT) in Aug/Sep 2021; 0.4–6 bp after matching; 51 missing ICESEMIT closes; 48M shares implied volume (2012); index switch date | `data_validation.csv`; `results/log_build_daily_flow.txt` | `manuscript_tables.py`, `build_daily_flow.py` |
| §2.2 21 early-close days | `data_validation.csv` | `manuscript_tables.py` |
| **§2.3** close within 0.8 bp of Bloomberg; daily correlation 0.998; 5-minute correlation 0.986; 2,718 days, 5 Jan 2016 – 24 Nov 2026; beta 1.39 | `data_validation.csv`; `results/key_numbers.csv` | `manuscript_tables.py` |
| **§3.1** table (trade per 1% move, median trade, intensity) | `T1_flow_by_year.csv` (all years; the manuscript shows a subset) | `manuscript_tables.py` |
| §3.1 SOXL 81% / SOXS 16%; 5 Nov 2026 −12.9%, −$23.2bn, 72%; 30 Oct 2026 −$16.3bn | `results/key_numbers.csv` | `manuscript_tables.py` |
| Figure 1 | `figures/fig1_flow_growth.png` | `figures.py` |
| **§3.2** regression table and t = 0.6, −2.8, −1.7, −0.2, 2.1 | `results/baseline_regressions.csv` | `baseline_regressions.py` |
| §3.2 t = −3.6 with winsorized data | `results/key_numbers.csv` | `manuscript_tables.py` |
| §3.2 13% / 56% / 44% reversed; Figure 2 | `T2_reversal_by_period.csv`; `figures/fig2_snapback_by_period.png` | `manuscript_tables.py`, `figures.py` |
| **§3.3** table (directional snapback, 1 bp) | `T3_directional_snapback.csv` (from `results/backtest_snap.csv`) | `backtest.py`, `manuscript_tables.py` |
| §3.3 long on 92% of days; shorts earn nothing; simple OLS long 88%, shorts 5.7 bp; Sharpe difference 0.14, p = 0.32 | `results/key_numbers.csv` | `manuscript_tables.py` |
| §3.3 15:30–close strategies: follow the flow −0.72, momentum −1.04, fade above 5%: 2.9 bp, 0.53, 0.16 | `results/backtest_late.csv`; `results/key_numbers.csv` | `backtest.py` |
| **§3.4** main table (IC, gross bp, Sharpe at 0/0.5/1/2 bp, drawdown) | `T4_market_neutral.csv` | `manuscript_tables.py` |
| §3.4 bootstrap 90% CI [0.000, 0.030]; clock test IC 0.043 | `results/robustness.txt` | `robustness.py` |
| §3.4 gain positive in 2020–22 and 2026; negative IC in 2019 and 2023 | `results/ic_by_year.csv`; `results/key_numbers.csv` | `robustness.py` |
| §3.4 beats 40/40 across-year (mean 0.037) and 30/40 within-year (mean 0.046) placebos; Figure 3 | `results/placebo_ic.csv`, `results/placebo_within_year_ic.csv`; `figures/fig3_ic_vs_placebo.png` | `robustness.py`, `figures.py` |
| §3.4 SHAP ranking; Figure 4 | `shap_importance.csv`; `figures/fig4_shap.png` | `manuscript_tables.py`, `figures.py` |
| §3.4 error analysis (VIX and flow terciles: 0.094, 0.063, 9.2 bp, 0.000–0.013) | `T5_error_analysis.csv` | `manuscript_tables.py` |
| §3.4 high-flow table (2,218 / 909 / 419 days) | `results/high_flow_trading.csv` | `robustness.py` |
| Figure 5 | `figures/fig5_equity_curves.png` | `figures.py` |
| **§3.5** Nasdaq-100 replication | `results/replication_ndx_close.txt` (and `_vwap.txt`) | `replication_ndx.py` |
| §3.5 flow net of creations (correlation −0.60, IC 0.051, Sharpe 0.93 vs 0.72, p = 0.13, placebo) | `results/extensions.txt`, `results/placebo_e2_sharpe.csv` | `extensions.py` |
| §3.5 regime model (Sharpe 0.49; IC 0.067 vs −0.020) | `results/extensions.txt`, `results/extensions_e2_e3.csv` | `extensions.py` |
| §3.5 closing-price sensitivity (9% / 56% / 45%, t −3.4; IC 0.038 vs 0.036) | `results/sensitivity_close_soxx.txt` | `sensitivity_close.py` |
| **§4** IC gain 0.022 and ~50 dropped days in an earlier, faulty version of the pipeline | Not reproduced by design: describes the bug fixed on 3 December 2026, as explained in the manuscript | – |
| §4.1 runtime about five minutes | Timed on a fresh clone | `run_all.sh` |

Not from this pipeline: the practitioner claim of "~$21B" (§1.2, §3.1) is quoted from a public social-media thread.
