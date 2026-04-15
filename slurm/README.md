# Running on Delta AI (NCSA)

Delta AI = NVIDIA Grace Hopper (GH200) nodes, 4× GH200 per node, 96 GB HBM3 per GPU, ARM64 CPU, CUDA 12.9, Slurm scheduler, partition `ghx4` (48 h max walltime) and `ghx4-interactive` (2 h max).

Docs: https://docs.ncsa.illinois.edu/systems/deltaai/en/latest/user-guide/running-jobs.html

## 0. First login

```bash
ssh <your-username>@login.deltaai.ncsa.illinois.edu   # or whichever login host
cd ~                                                  # or wherever you want the repo
# Transfer the repo (laptop → server)
# On your laptop:
#   rsync -avz --exclude='.venv' --exclude='outputs' --exclude='data/splits' \
#     --exclude='data/entities' --exclude='data/teacher' --exclude='data/scord' \
#     /path/to/OutPerform_v.1.0.0-Claude/ user@login.deltaai.ncsa.illinois.edu:~/outperform/
cd ~/outperform

# Find your account(s)
accounts
# Pick one and export it (used by every submit script)
export ACCOUNT=bbki-delta-gpu        # EXAMPLE — replace with yours
echo "export ACCOUNT=$ACCOUNT" >> ~/.bashrc
```

## 1. Bootstrap the environment (one time)

```bash
bash slurm/setup_env.sh
# This:
#   - loads module python/miniforge3_pytorch (torch + CUDA 12.9 for ARM/GH200)
#   - creates .venv with --system-site-packages (inherits the module's torch)
#   - pip installs the project + scispaCy model
#   - runs pytest -q for a sanity check

cp .env.example .env
$EDITOR .env    # set OPENROUTER_API_KEY and HF_TOKEN
```

## 2. Pick good nodes — what to look at

```bash
sinfo -s                         # partition summary (avail / idle / alloc / total)
sinfo -p ghx4 -N -o "%n %T %C %m %G"   # per-node: state, cpu usage, mem, gres
squeue -u $USER                  # your jobs
squeue -p ghx4 | head            # what else is running on the partition
sview                            # GUI view of queue + nodes
```

**Rule of thumb for this project:**
- One GH200 (96 GB HBM3) is plenty for any 7–13B LoRA run — no need for `--nodes>1`.
- Request `--cpus-per-task=16` and `--mem=80g` for decoder training; `--cpus-per-task=8 --mem=32g` for encoder.
- Pick `ghx4` (batch, up to 48 h). Use `ghx4-interactive` only for debugging / sanity checks.
- Don't use `--exclusive` — node-sharing is fine and saves your allocation.

## 3. Interactive sanity check (30 min)

```bash
srun --account=$ACCOUNT \
     --partition=ghx4-interactive \
     --nodes=1 \
     --gpus-per-node=1 \
     --cpus-per-task=16 \
     --mem=64g \
     --time=00:30:00 \
     --pty bash

# Inside the interactive shell:
module load python/miniforge3_pytorch
source .venv/bin/activate
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"
python -m outperform.data.splits          # ~5 sec
python -m outperform.data.entities        # ~15 min
pytest -q
exit
```

If that all works, you're ready for batch submissions.

## 4. Submit the data pipeline

```bash
sbatch --account=$ACCOUNT slurm/data_pipeline.sbatch
# Produces data/splits, data/entities, data/teacher, data/scord, data/crosslingual
# Runtime: ~4-6 h (teacher stage dominates). Spends ~$30-50 via OpenRouter.
```

Monitor:
```bash
squeue -u $USER
tail -f logs/slurm/scord-data-*.out
```

## 5. Submit Phase E (reproduction gate)

```bash
./slurm/submit_repro.sh         # 3 jobs
# Wait for them to finish, then verify the Mistral-7B+rationale result is within ±0.5%
# of the paper's 0.6454 / 0.6436.
cat outputs/repro_mistral7b_rationale_s42/test_metrics.json
```

**STOP HERE if reproduction fails.** Debug before spending more budget.

## 6. Submit Phase F (modern backbones)

```bash
./slurm/submit_modern.sh        # 24 jobs (8 configs × 3 seeds)
```

These are all independent — Slurm will run as many in parallel as your allocation and the partition allow. Watch throughput with `squeue -u $USER`.

## 7. Submit Phase G (ablation) — two stages

```bash
# Stage 1: pre-pivot (C1 + C6, 2 seeds = 4 jobs)
./slurm/submit_ablation.sh prepivot

# After those finish, check the pivot rule
source .venv/bin/activate
python scripts/pivot_decision.py
# Output either PROCEED or PIVOT. If PROCEED:

# Stage 2: everything else (20 more jobs)
./slurm/submit_ablation.sh full
```

## 8. Submit Phase H (evaluation)

```bash
./slurm/submit_eval.sh
# Aggregates results, runs ROUGE/BERTScore, paired bootstrap, LLM judge
# (OpenRouter), causal perturbation, cross-lingual, and builds paper tables.
```

## 9. TensorBoard — viewing curves

```bash
# On the login node:
source .venv/bin/activate
tensorboard --logdir outputs --bind_all --port 6006

# On your laptop (separate terminal):
ssh -NL 6006:localhost:6006 <user>@login.deltaai.ncsa.illinois.edu

# Then open http://localhost:6006 in your browser.
```

You will see `train/loss`, `train/lr`, `dev/macro_f1`, etc. for every run overlaid.

## 10. Monitoring jobs

| Command | What it does |
|---|---|
| `squeue -u $USER` | your queue + running jobs |
| `squeue -j <jobid>` | one job detail |
| `scontrol show job <jobid>` | full metadata |
| `scancel <jobid>` | kill a job |
| `scancel -u $USER -n repro_bert` | kill by name pattern |
| `sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS,ReqMem,NodeList` | post-hoc accounting |
| `tail -f logs/slurm/<jobname>-<jobid>.out` | live stdout |
| `tail -f logs/runs/<label>_*.log` | the timestamped per-run tee (in addition to slurm's) |

## 11. Common pitfalls on Delta AI

1. **ARM wheels.** Everything in `pyproject.toml` has ARM64 Linux wheels. `bitsandbytes` was removed because it's flaky on aarch64 and unused here.
2. **Module vs venv.** Always `module load python/miniforge3_pytorch` *before* `source .venv/bin/activate`. The venv was created with `--system-site-packages` so it inherits the module's torch.
3. **Home vs scratch.** The repo lives in `$HOME` (`/u/<user>`). For very large checkpoints, consider moving `outputs/` to `/work/nvme/` (fast scratch) via `--constraint=worknvme` — but our LoRA adapters are small, so `$HOME` is fine.
4. **API keys in batch jobs.** `sbatch` inherits your environment only if you pass `--export=ALL,...`. The submit scripts already do this. `.env` is read by `dotenv` inside Python so it works regardless.
5. **Walltime.** `ghx4` caps at 48 h. Every individual training run in this project finishes in 2–4 h, so 6-h walltime in the templates is a safe default with room for slowdowns.
