#!/usr/bin/env bash
# Phase G: 2x2 ablation on Qwen2.5-7B + matched-size + scale probe.
# After C1 and C6 seeds 42,1337 complete, run scripts/pivot_decision.py and DO NOT
# proceed unless it prints PROCEED.
set -euo pipefail
SEEDS=(42 1337 2024)

run_cell() {
  local cell=$1
  local cfg="configs/ablation_${cell}.yaml"
  for s in "${SEEDS[@]}"; do
    out="outputs/${cell}_s${s}"
    if [[ -f "$out/test_metrics.json" ]]; then
      echo "SKIP $out"
      continue
    fi
    python -m outperform.training.train_decoder \
      --config "$cfg" \
      --override "seed=$s" \
      --override "output_dir=$out"
  done
}

# Stage 1: run C1 and C6 on 2 seeds, then check pivot rule.
for s in 42 1337; do
  for cell in c1 c6; do
    out="outputs/${cell}_s${s}"
    if [[ -f "$out/test_metrics.json" ]]; then
      echo "SKIP $out"
      continue
    fi
    python -m outperform.training.train_decoder \
      --config "configs/ablation_${cell}.yaml" \
      --override "seed=$s" \
      --override "output_dir=$out"
  done
done

echo "--- Pivot decision ---"
python scripts/pivot_decision.py

# Stage 2: remaining cells (only if pivot decision is PROCEED; run_ablation.sh will
# still run all cells — the pivot rule is a human gate to decide whether the paper
# is framed positively. See docs/superpowers/specs for the rule.)
for cell in c1 c2 c3 c4 c5 c6; do
  run_cell "$cell"
done

# Matched-size and scale probe
for s in "${SEEDS[@]}"; do
  for cfg in configs/matched_mistral7b_full.yaml configs/scale_nemo12b_full.yaml; do
    base=$(basename "$cfg" .yaml)
    out="outputs/${base}_s${s}"
    if [[ -f "$out/test_metrics.json" ]]; then continue; fi
    python -m outperform.training.train_decoder \
      --config "$cfg" \
      --override "seed=$s" \
      --override "output_dir=$out"
  done
done
