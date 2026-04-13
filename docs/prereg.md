# Pre-registration: SCoRD-CEGR Healthcare Sentiment Reasoning

Date: 2026-04-13
Spec: docs/superpowers/specs/2026-04-13-scord-cegr-design.md

## Models (fixed before running)
Reproduction: BERT-base, Mistral-7B-v0.1 (label-only), Mistral-7B-v0.1 (label+human-rationale)
Modern: BioClinicalBERT, PubMedBERT, Llama-3.1-8B, Qwen2.5-7B, Mistral-NeMo-12B (label-only + label+rationale)
Ablation (C1-C6): Qwen2.5-7B with/without SCoRD × with/without CEGR (lambda=0 or 0.1)
Matched-size: Mistral-7B-v0.1 + SCoRD + CEGR (lambda=0.1)
Scale probe: Mistral-NeMo-12B + SCoRD + CEGR (lambda=0.1)
Seeds: {42, 1337, 2024}

## Hyperparameters (fixed)
LoRA rank=16 on q/k/v/o; LR=2e-4 (LoRA), 2e-5 (encoder FT); batch=16 effective; epochs=5
early-stop on dev macro-F1 patience=1; warmup=5%; max_seq_len=512; bf16 AdamW.

## Evaluation (fixed)
Classification: accuracy, macro-F1, per-class F1. Paired bootstrap 10k resamples, alpha=0.05.
Rationale automatic: ROUGE-1/2/L/Lsum, BERTScore (roberta-large).
LLM judge: Claude Opus 4.6, 300 stratified test items, rubric of
(transcript faithfulness, label support, clinical plausibility); require
author-judge Spearman rho >= 0.6 on 50 calibration items.
Causal perturbation: Faithfulness Rate, Sufficiency Rate.
Cross-lingual: zero-shot evaluation on FR/DE/ZH/VI test splits.

## Pivot rule
After training C1 and C6 on 2 of 3 seeds, compute dev macro-F1. If
mean(C6) - mean(C1) < 0.005 (0.5 percentage points absolute) on dev,
stop the method track and pivot to the negative-result framing.

## Tuning protocol
All hyperparameter tuning on dev split only. Test set touched once per model.

OSF DOI: <fill in after registration>
Author signature: ____________  Date: 2026-04-13
