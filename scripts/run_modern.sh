#!/usr/bin/env bash
# Phase F: modern-backbones tier. 8 configs x 3 seeds = 24 runs.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_lib.sh

SEEDS=(42 1337 2024)
ENCODER_CFGS=(
  configs/modern_bioclinicalbert.yaml
  configs/modern_pubmedbert.yaml
)
DECODER_CFGS=(
  configs/modern_qwen25_7b_label.yaml
  configs/modern_qwen25_7b_rationale.yaml
  configs/modern_llama31_8b_label.yaml
  configs/modern_llama31_8b_rationale.yaml
  configs/modern_nemo12b_label.yaml
  configs/modern_nemo12b_rationale.yaml
)

TOTAL=$(( (${#ENCODER_CFGS[@]} + ${#DECODER_CFGS[@]}) * ${#SEEDS[@]} ))
I=0
T0=$(date +%s)

run_one_encoder() {
  local cfg=$1 seed=$2
  local base=$(basename "$cfg" .yaml)
  local out="outputs/${base}_s${seed}"
  tick
  if already_done "$out"; then
    echo "SKIP $out (already done)"
    return
  fi
  run_logged "${base}_s${seed}" \
    python -m outperform.training.train_encoder \
      --config "$cfg" \
      --override "seed=$seed" \
      --override "output_dir=$out"
}

run_one_decoder() {
  local cfg=$1 seed=$2
  local base=$(basename "$cfg" .yaml)
  local out="outputs/${base}_s${seed}"
  tick
  if already_done "$out"; then
    echo "SKIP $out (already done)"
    return
  fi
  run_logged "${base}_s${seed}" \
    python -m outperform.training.train_decoder \
      --config "$cfg" \
      --override "seed=$seed" \
      --override "output_dir=$out"
}

for cfg in "${ENCODER_CFGS[@]}"; do
  for s in "${SEEDS[@]}"; do
    run_one_encoder "$cfg" "$s"
  done
done

for cfg in "${DECODER_CFGS[@]}"; do
  for s in "${SEEDS[@]}"; do
    run_one_decoder "$cfg" "$s"
  done
done

echo ""
echo "Modern tier complete. Aggregate with: python scripts/aggregate_results.py"
