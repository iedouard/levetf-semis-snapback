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
python src/figures.py
