#!/usr/bin/env bash
# Phase H: all evaluation metrics across every run in outputs/.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_lib.sh

TOTAL=7
I=0
T0=$(date +%s)

tick; run_logged "eval_aggregate"       python scripts/aggregate_results.py
tick; run_logged "eval_auto"            python scripts/eval_all_automatic.py
tick; run_logged "eval_significance"    python scripts/eval_significance.py
tick; run_logged "eval_llm_judge"       python scripts/run_llm_judge.py
tick; run_logged "eval_perturb"         python scripts/run_perturb.py
tick; run_logged "eval_crosslingual"    python scripts/run_crosslingual.py
tick; run_logged "eval_build_tables"    python scripts/build_paper_tables.py

echo ""
echo "--- Final paper tables ---"
ls -l results/table_*.csv 2>/dev/null || echo "(no tables yet)"
