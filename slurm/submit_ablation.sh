#!/usr/bin/env bash
# Submit Phase G ablation: 6 cells x 3 seeds + matched + scale probe.
# Phase A (pre-pivot): only submit C1 and C6 on 2 seeds first, so the pivot
# decision can be evaluated before the full 24 runs.
#
# Usage:
#   ACCOUNT=... ./slurm/submit_ablation.sh prepivot   # C1 + C6 on seeds 42,1337
#   ACCOUNT=... ./slurm/submit_ablation.sh full       # all cells, all seeds, plus extras
set -euo pipefail
cd "$(dirname "$0")/.."

: "${ACCOUNT:?Set ACCOUNT=...}"
PHASE="${1:-full}"
SEEDS=(42 1337 2024)

submit_cell() {
  local cell=$1 seed=$2
  local out="outputs/${cell}_s${seed}"
  if [[ -f "$out/test_metrics.json" ]]; then
    echo "SKIP $cell s$seed"
    return
  fi
  sbatch \
    --account="$ACCOUNT" \
    --job-name="abl_${cell}_s${seed}" \
    --export=ALL,CFG="configs/ablation_${cell}.yaml",SEED="$seed",OUT="$out",KIND=decoder \
    slurm/train.sbatch
}

submit_extra() {
  local cfg=$1 seed=$2
  local base=$(basename "$cfg" .yaml)
  local out="outputs/${base}_s${seed}"
  if [[ -f "$out/test_metrics.json" ]]; then return; fi
  sbatch \
    --account="$ACCOUNT" \
    --job-name="${base}_s${seed}" \
    --export=ALL,CFG="$cfg",SEED="$seed",OUT="$out",KIND=decoder \
    slurm/train.sbatch
}

case "$PHASE" in
  prepivot)
    for s in 42 1337; do
      submit_cell c1 "$s"
      submit_cell c6 "$s"
    done
    echo ""
    echo "After these 4 jobs finish, run: python scripts/pivot_decision.py"
    ;;
  full)
    for cell in c1 c2 c3 c4 c5 c6; do
      for s in "${SEEDS[@]}"; do submit_cell "$cell" "$s"; done
    done
    for cfg in configs/matched_mistral7b_full.yaml configs/scale_nemo12b_full.yaml; do
      for s in "${SEEDS[@]}"; do submit_extra "$cfg" "$s"; done
    done
    ;;
  *)
    echo "Usage: $0 {prepivot|full}" >&2
    exit 1
    ;;
esac

echo ""
echo "Submitted. Monitor: squeue -u \$USER"
