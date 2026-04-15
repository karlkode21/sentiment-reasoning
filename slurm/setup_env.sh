#!/usr/bin/env bash
# One-time environment bootstrap on Delta AI (NCSA).
# Run this once from a login node (interactive shell).
#
# Usage:
#   cd ~/outperform         # or wherever you scp'd the repo
#   bash slurm/setup_env.sh
#
# Delta AI is ARM64 (NVIDIA Grace) + NVIDIA H100 (GH200 Grace Hopper, 96 GB HBM3).
# Use the NCSA-provided miniforge PyTorch module — it already has a CUDA 12.9
# + torch build that matches the driver and the ARM architecture.

set -euo pipefail

module purge
module load python/miniforge3_pytorch
module list

# Create a project-local venv on top of the module's Python
# (so scispaCy/peft/etc can install without touching the module).
if [[ ! -d .venv ]]; then
  python -m venv --system-site-packages .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip

# Core project dependencies (torch is inherited from the module)
pip install --no-build-isolation -e ".[dev]"

# scispaCy biomedical NER model (CEGR entity extractor)
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_scibert-0.5.4.tar.gz

# Sanity: test imports
python -c "
import torch, transformers, peft, spacy, pandas
print('torch     =', torch.__version__, '| cuda =', torch.cuda.is_available())
print('transformers =', transformers.__version__)
print('peft      =', peft.__version__)
print('spacy     =', spacy.__version__)
print('pandas    =', pandas.__version__)
"

# Unit tests (no GPU, no API calls)
pytest -q || true

echo ""
echo "Environment ready. Next steps:"
echo "  1. Copy .env.example to .env and set OPENROUTER_API_KEY + HF_TOKEN"
echo "  2. Request an interactive GPU for a 30-min sanity test:"
echo "     srun --account=\$ACCOUNT --partition=ghx4-interactive --nodes=1 \\"
echo "          --gpus-per-node=1 --cpus-per-task=16 --mem=64g --time=00:30:00 --pty bash"
echo "  3. Inside the interactive shell, run the data pipeline sanity:"
echo "     source .venv/bin/activate && python -m outperform.data.splits"
