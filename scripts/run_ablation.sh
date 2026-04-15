#!/usr/bin/env bash
# Phase G: 2x2 ablation + matched-size + scale probe.
# 6 cells x 3 seeds + 2 extras x 3 seeds = 24 runs.
# The pivot rule is evaluated after C1 and C6 have 2 seeds each (4 runs total).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_lib.sh

SEEDS=(42 1337 2024)
CELLS=(c1 c2 c3 c4 c5 c6)
EXTRA_CFGS=(
  configs/matched_mistral7b_full.yaml
  configs/scale_nemo12b_full.yaml
)

TOTAL=$(( ${#CELLS[@]} * ${#SEEDS[@]} + ${#EXTRA_CFGS[@]} * ${#SEEDS[@]} ))
I=0
T0=$(date +%s)

run_cell_seed() {
  local cell=$1 seed=$2
  local out="outputs/${cell}_s${seed}"
  tick
  if already_done "$out"; then
    echo "SKIP $out (already done)"
    return
  fi
  run_logged "ablation_${cell}_s${seed}" \
    python -m outperform.training.train_decoder \
      --config "configs/ablation_${cell}.yaml" \
      --override "seed=$seed" \
      --override "output_dir=$out"
}

run_extra_seed() {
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

# Pre-pivot: run C1 and C6 seeds 42 + 1337 first so pivot_decision.py can evaluate.
for s in 42 1337; do
  run_cell_seed c1 "$s"
  run_cell_seed c6 "$s"
done

echo ""
echo "--- Pivot decision check (C1 vs C6 on 2 seeds) ---"
python scripts/pivot_decision.py

# Continue with all remaining cells + seeds (full 2x2 table)
for cell in "${CELLS[@]}"; do
  for s in "${SEEDS[@]}"; do
    run_cell_seed "$cell" "$s"
  done
done

# Matched-size and scale probe
for cfg in "${EXTRA_CFGS[@]}"; do
  for s in "${SEEDS[@]}"; do
    run_extra_seed "$cfg" "$s"
  done
done

echo ""
echo "Ablation phase complete."
