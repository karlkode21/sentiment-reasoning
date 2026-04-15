#!/usr/bin/env bash
# Submit the Phase E reproduction gate (3 runs, 1 seed each).
set -euo pipefail
cd "$(dirname "$0")/.."

: "${ACCOUNT:?Set ACCOUNT=... (see \`accounts\` on Delta AI)}"

submit() {
  local kind=$1 cfg=$2 label=$3
  local out="outputs/${label}_s42"
  if [[ -f "$out/test_metrics.json" ]]; then
    echo "SKIP $label (already done)"
    return
  fi
  sbatch \
    --account="$ACCOUNT" \
    --job-name="$label" \
    --export=ALL,CFG="$cfg",SEED=42,OUT="$out",KIND="$kind" \
    slurm/train.sbatch
}

submit encoder configs/repro_bert.yaml                  repro_bert
submit decoder configs/repro_mistral7b_label.yaml       repro_mistral7b_label
submit decoder configs/repro_mistral7b_rationale.yaml   repro_mistral7b_rationale

echo ""
echo "Submitted. Monitor with: squeue -u \$USER"
