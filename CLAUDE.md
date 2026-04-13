# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **research dataset repository** for the paper "Sentiment Reasoning for Healthcare" (Nguyen et al., 2024). It is not a software project — there is no build system, runtime, or test infrastructure.

- **Paper**: https://arxiv.org/abs/2407.21054
- **Dataset on Hugging Face**: https://huggingface.co/datasets/leduckhai/Sentiment-Reasoning
- **Code repository**: https://github.com/leduckhai/Sentiment-Reasoning

## Dataset Structure

| File | Rows | Purpose |
|------|------|---------|
| `train-dataset.csv` | 5,611 | Training split |
| `test-dataset.csv` | 2,189 | Test split |

**CSV Schema** (3 columns):
- `statement` — healthcare conversation snippet
- `sentiment` — label: `positive`, `negative`, or `neutral`
- `rationale` — brief natural-language explanation of the sentiment assignment

## Research Context

The dataset supports **Sentiment Reasoning**: a multitask learning framework where models predict a sentiment label *and* generate a rationale explaining the prediction. Key findings from the paper:

- Rationale-augmented fine-tuning yields ~+2% accuracy and macro-F1
- ASR-derived transcript quality is comparable to human transcripts for rationale generation
- Dataset covers 5 languages; this local copy contains the English portion

Source audio comes from healthcare/medical discussion programs. Training code and pretrained models live in the GitHub repo above, not here.
