#!/usr/bin/env bash
#SBATCH --job-name=scord-data
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --gpus-per-node=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#
# Data pipeline: splits + entities + teacher + SCoRD + cross-lingual.
# Teacher generation requires OPENROUTER_API_KEY in .env.
# NOTE: set --account=YOUR_ACCOUNT via `sbatch --account=... slurm/data_pipeline.sbatch`
#       or add `#SBATCH --account=YOUR_ACCOUNT` above.

set -euo pipefail
mkdir -p logs/slurm

module purge
module load python/miniforge3_pytorch
source .venv/bin/activate

echo "Node: $(hostname)"
echo "GPU : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo none)"
echo "Time: $(date)"

# Stage 0 + 1: splits + scispaCy entities (CPU/GPU light)
python -m outperform.data.splits
python -m outperform.data.entities

# Optional: audit entity precision before proceeding
python scripts/audit_entities.py > logs/entity_audit.txt || true

# Stage 2: teacher rationales (OpenRouter, ~3-6 h, ~$30-50)
python -m outperform.data.teacher

# Stage 3: SCoRD consistency filter
python -m outperform.data.scord

# Stage 4: cross-lingual test splits
python -m outperform.data.crosslingual

echo "Data pipeline complete: $(date)"
