#!/usr/bin/env bash
# Phase F: modern-backbones tier. 10 configs x 3 seeds = 30 runs.
set -euo pipefail
SEEDS=(42 1337 2024)

run_decoder() {
  local cfg=$1
  local base=$(basename "$cfg" .yaml)
  for s in "${SEEDS[@]}"; do
    out="outputs/${base}_s${s}"
    if [[ -f "$out/test_metrics.json" ]]; then
      echo "SKIP $out (already done)"
      continue
    fi
    python -m outperform.training.train_decoder \
      --config "$cfg" \
      --override "seed=$s" \
      --override "output_dir=$out"
  done
}

run_encoder() {
  local cfg=$1
  local base=$(basename "$cfg" .yaml)
  for s in "${SEEDS[@]}"; do
    out="outputs/${base}_s${s}"
    if [[ -f "$out/test_metrics.json" ]]; then
      echo "SKIP $out"
      continue
    fi
    python -m outperform.training.train_encoder \
      --config "$cfg" \
      --override "seed=$s" \
      --override "output_dir=$out"
  done
}

run_encoder configs/modern_bioclinicalbert.yaml
run_encoder configs/modern_pubmedbert.yaml

for family in qwen25_7b llama31_8b nemo12b; do
  run_decoder "configs/modern_${family}_label.yaml"
  run_decoder "configs/modern_${family}_rationale.yaml"
done

echo "Modern tier complete. Run: python scripts/aggregate_results.py"
