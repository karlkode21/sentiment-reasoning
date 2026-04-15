#!/usr/bin/env bash
# Phase H: evaluation pipeline (single CPU-heavy job; LLM judge uses OpenRouter).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ACCOUNT:?Set ACCOUNT=...}"

sbatch \
  --account="$ACCOUNT" \
  --job-name="scord-eval" \
  --partition=ghx4 \
  --nodes=1 \
  --cpus-per-task=16 \
  --mem=80g \
  --gpus-per-node=1 \
  --time=08:00:00 \
  --output=logs/slurm/%x-%j.out \
  --error=logs/slurm/%x-%j.err \
  --wrap="set -euo pipefail; \
module purge; \
module load python/miniforge3_pytorch; \
source .venv/bin/activate; \
python scripts/aggregate_results.py; \
python scripts/eval_all_automatic.py; \
python scripts/eval_significance.py; \
python scripts/run_llm_judge.py; \
python scripts/run_perturb.py; \
python scripts/run_crosslingual.py; \
python scripts/build_paper_tables.py"

echo "Submitted scord-eval. Monitor: squeue -u \$USER"
