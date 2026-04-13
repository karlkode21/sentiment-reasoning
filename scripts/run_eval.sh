#!/usr/bin/env bash
# Phase H: all evaluation metrics across every run in outputs/.
set -euo pipefail

python scripts/aggregate_results.py
python scripts/eval_all_automatic.py
python scripts/eval_significance.py
python scripts/run_llm_judge.py
python scripts/run_perturb.py
python scripts/run_crosslingual.py
python scripts/build_paper_tables.py

echo "--- Final paper tables ---"
ls -l results/table_*.csv
