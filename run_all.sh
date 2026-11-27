#!/usr/bin/env bash
# Reproduces every number and figure from the raw data in data/raw/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/processed results figures
python src/build_daily_flow.py data/raw/Capstone_LevETF_Semis_Bloomberg_2012-2026.xlsx data/processed/daily_flow.csv
python src/build_intraday_dataset.py
python src/baseline_regressions.py
python src/model_walkforward.py
python src/backtest.py
python src/robustness.py
python src/extensions.py | tee results/extensions.txt
CLOSE_MODE=close python src/replication_ndx.py | tee results/replication_ndx_close.txt
CLOSE_MODE=vwap python src/replication_ndx.py | tee results/replication_ndx_vwap.txt
python src/sensitivity_close.py | tee results/sensitivity_close_soxx.txt
python src/figures.py
