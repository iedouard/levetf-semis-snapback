#!/usr/bin/env bash
# Reproduces every number, table and figure in the manuscript from the raw data in data/raw/.
# Usage: bash run_all.sh        (about 5 minutes on a laptop)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/processed data/derived results/tables figures
python src/build_daily_flow.py data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx data/processed/daily_flow.csv | tee results/log_build_daily_flow.txt
python src/build_intraday_dataset.py | tee results/log_build_intraday.txt
python src/baseline_regressions.py | tee results/log_baseline_regressions.txt
python src/model_walkforward.py | tee results/log_model_walkforward.txt
python src/backtest.py | tee results/log_backtest.txt
python src/robustness.py | tee results/robustness.txt
python src/extensions.py | tee results/extensions.txt
CLOSE_MODE=close python src/replication_ndx.py | tee results/replication_ndx_close.txt
CLOSE_MODE=vwap python src/replication_ndx.py | tee results/replication_ndx_vwap.txt
python src/sensitivity_close.py | tee results/sensitivity_close_soxx.txt
python src/manuscript_tables.py | tee results/log_manuscript_tables.txt
python src/figures.py
echo "Done. Aggregated results: results/ and results/tables/. Figures: figures/. Daily-level files: data/derived/ (not shared)."
