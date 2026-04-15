#!/usr/bin/env bash
# Phase E: reproduction gate. Must pass before proceeding.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_lib.sh

TOTAL=3
I=0
T0=$(date +%s)

tick
run_logged "repro_bert" \
  python -m outperform.training.train_encoder --config configs/repro_bert.yaml

tick
run_logged "repro_mistral7b_label" \
  python -m outperform.training.train_decoder --config configs/repro_mistral7b_label.yaml

tick
run_logged "repro_mistral7b_rationale" \
  python -m outperform.training.train_decoder --config configs/repro_mistral7b_rationale.yaml

echo ""
echo "--- Reproduction results ---"
for d in outputs/repro_*; do
  echo "$d:"
  cat "$d/test_metrics.json" 2>/dev/null || echo "  (missing)"
done

echo ""
echo "Compare Mistral-7B+rationale to paper Table 8 (Acc 0.6454, Macro-F1 0.6436)."
echo "If outside +/- 0.5%, stop and debug before proceeding."
