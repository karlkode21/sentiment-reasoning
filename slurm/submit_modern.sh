#!/usr/bin/env bash
# Submit Phase F modern-backbones tier: 8 configs x 3 seeds = 24 jobs.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${ACCOUNT:?Set ACCOUNT=...}"

SEEDS=(42 1337 2024)

submit_one() {
  local kind=$1 cfg=$2 seed=$3
  local base=$(basename "$cfg" .yaml)
  local out="outputs/${base}_s${seed}"
  if [[ -f "$out/test_metrics.json" ]]; then
    echo "SKIP $base s$seed"
    return
  fi
  sbatch \
    --account="$ACCOUNT" \
    --job-name="${base}_s${seed}" \
    --export=ALL,CFG="$cfg",SEED="$seed",OUT="$out",KIND="$kind" \
    slurm/train.sbatch
}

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

for cfg in "${ENCODER_CFGS[@]}"; do
  for s in "${SEEDS[@]}"; do submit_one encoder "$cfg" "$s"; done
done
for cfg in "${DECODER_CFGS[@]}"; do
  for s in "${SEEDS[@]}"; do submit_one decoder "$cfg" "$s"; done
done

echo ""
echo "Submitted 24 jobs. Monitor: squeue -u \$USER"
