# OutPerform: SCoRD-CEGR for Healthcare Sentiment Reasoning

Implementation for *SCoRD-CEGR: Self-Consistent, Clinically-Grounded Rationale Distillation for Healthcare Sentiment Reasoning*. Targets ACL/EMNLP Findings 2026.

- Spec: `docs/superpowers/specs/2026-04-13-scord-cegr-design.md`
- Plan: `docs/superpowers/plans/2026-04-13-scord-cegr-implementation.md`
- Base paper: https://arxiv.org/abs/2407.21054
- Dataset: https://huggingface.co/datasets/leduckhai/Sentiment-Reasoning

## Server setup

```bash
# 1. clone + venv
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

# 2. scispaCy model (CEGR entity extractor)
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_scibert-0.5.4.tar.gz

# 3. API keys (OpenRouter handles both teacher + judge)
cp .env.example .env
$EDITOR .env          # fill OPENROUTER_API_KEY, HF_TOKEN

# 4. sanity: run the unit tests
pytest -q             # every test except those needing GPU/API
```

## Running the pipeline

```bash
make data        # stages 0-1 (splits + scispaCy entities)
# stages 2-3 (teacher rationales + SCoRD filter) — requires OPENROUTER_API_KEY, ~$30-50
python -m outperform.data.teacher
python -m outperform.data.scord
# stage 4 (cross-lingual test splits) — requires HF_TOKEN
python -m outperform.data.crosslingual

make repro       # phase E: reproduction gate (~3-5 GPU hrs)
make modern      # phase F: modern backbones tier (~60-90 GPU hrs)
make ablate      # phase G: 2x2 ablation + matched-size + scale probe
make eval        # phase H: all evaluation metrics
```

## Layout

```
src/outperform/     # package
  data/             # stages 0-4
  training/         # dataset, collator, loss, LoRA, entrypoints
  eval/             # classification, bootstrap, ROUGE/BERTScore, LLM-judge, perturbation
  utils/            # seeds, logging, io, prompts
tests/              # pytest
configs/            # YAML per run
scripts/            # bash wrappers + one-off Python utilities
data/               # (gitignored) artifacts
outputs/            # (gitignored) checkpoints + predictions
results/            # (tracked) CSV tables + figures
docs/superpowers/   # spec + plan
paper/              # LaTeX scaffold
```

## Hardware assumptions

- 2–8× A100 80GB (or equivalent) for ~2 weeks wall clock.
- 1× A100 works but extends the modern + ablation phases proportionally.
- CPU-only is fine for the data pipeline (stages 0–4) and unit tests.

## Licenses

- Code: Apache-2.0
- LoRA adapters: Apache-2.0
- Teacher generations: Llama 3.1 Community License (redistributed per terms)
- Base dataset: per Nguyen et al. 2024 terms (HuggingFace)

**Not for clinical decision support.** Research use only.
