#!/usr/bin/env bash
#SBATCH --job-name=scord-train
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80g
#SBATCH --gpus-per-node=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#
# Parameterized training job. Submit with:
#
#   sbatch --account=YOUR_ACCOUNT \
#          --job-name=c6_s42 \
#          --export=ALL,CFG=configs/ablation_c6.yaml,SEED=42,OUT=outputs/c6_s42,KIND=decoder \
#          slurm/train.sbatch
#
# Required env vars (passed via --export):
#   CFG   — path to a YAML config (e.g. configs/ablation_c6.yaml)
#   SEED  — integer seed (42, 1337, 2024)
#   OUT   — output_dir override (e.g. outputs/c6_s42)
#   KIND  — "encoder" or "decoder" (picks train_encoder vs train_decoder)

set -euo pipefail
mkdir -p logs/slurm

: "${CFG:?CFG not set}"
: "${SEED:?SEED not set}"
: "${OUT:?OUT not set}"
: "${KIND:?KIND not set (encoder|decoder)}"

module purge
module load python/miniforge3_pytorch
source .venv/bin/activate

echo "Node : $(hostname)"
echo "GPU  : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Job  : $SLURM_JOB_ID"
echo "Cfg  : $CFG | Seed: $SEED | Out: $OUT | Kind: $KIND"
echo "Time : $(date)"
echo ""

case "$KIND" in
  encoder)
    python -m outperform.training.train_encoder \
      --config "$CFG" \
      --override "seed=$SEED" \
      --override "output_dir=$OUT"
    ;;
  decoder)
    python -m outperform.training.train_decoder \
      --config "$CFG" \
      --override "seed=$SEED" \
      --override "output_dir=$OUT"
    ;;
  *)
    echo "KIND must be encoder or decoder, got: $KIND" >&2
    exit 1
    ;;
esac

echo ""
echo "Test metrics:"
cat "$OUT/test_metrics.json" 2>/dev/null || echo "(missing)"
echo "Finished: $(date)"
