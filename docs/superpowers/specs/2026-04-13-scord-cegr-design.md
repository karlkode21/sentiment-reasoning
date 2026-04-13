# SCoRD-CEGR: Self-Consistent, Clinically-Grounded Rationale Distillation for Healthcare Sentiment Reasoning

**Design document (research spec)**
Date: 2026-04-13
Status: Draft for review
Target venue: ACL / EMNLP Findings 2026

---

## 1. Research Claim & Contributions

### 1.1 Headline claim

On the English subset of the Sentiment Reasoning dataset (Nguyen et al., 2024), a 7–8B student model trained with **SCoRD** (Self-Consistency Rationale Distillation from an open-weight teacher) and **CEGR** (Clinical-Entity-Grounded Rationale conditioning) outperforms the paper's best reported English result (Mistral-7B + rationale: Accuracy 0.6454, Macro-F1 0.6436) by a statistically significant margin (paired bootstrap, α = 0.05), and is the first work to report rationale-quality metrics (ROUGE, BERTScore, LLM-judge faithfulness, causal-perturbation faithfulness) on the English subset.

### 1.2 Baseline to beat (verified from paper Table 8)

| Model | Setting | Acc. | Mac-F1 |
|---|---|---|---|
| mBERT | Label only | 0.6001 | 0.5900 |
| BERT | Label only | 0.6143 | 0.6079 |
| mT0 | Label only | 0.6216 | 0.6130 |
| Flan-T5 | Label only | 0.6157 | 0.6048 |
| mT0 | Label + rationale | 0.6175 | 0.6094 |
| Flan-T5 | Label + rationale | 0.6326 | 0.6285 |
| Mistral-7B | Label only | 0.6290 | 0.6236 |
| **Mistral-7B** | **Label + rationale** | **0.6454** | **0.6436** |

The paper reported **no rationale-quality metrics** for the English subset.

### 1.3 Four contributions

1. **Empirical — definitive English benchmark.** Modern 2024–2025 open-weight LLMs (Llama-3.1-8B, Qwen2.5-7B, Mistral-NeMo-12B) and clinical encoders (BioClinicalBERT, PubMedBERT) evaluated under matched conditions; our SCoRD+CEGR student beats the prior best at both headline (Qwen2.5-7B) and matched-size (Mistral-7B) settings.
2. **Methodological — SCoRD and CEGR.** Two orthogonal, composable techniques validated via a full 2×2 ablation on a single shared student backbone.
3. **Evaluative — first rationale-quality report on the English subset.** ROUGE-{1,2,L,Lsum} + BERTScore (paper-protocol parity) plus LLM-judge faithfulness (Claude Opus 4.6) and causal-perturbation faithfulness (ERASER-style entity masking).
4. **Generalization — zero-shot cross-lingual.** Transfer the English-trained SCoRD+CEGR model to French, German, Chinese (Simplified), and Vietnamese splits of the same dataset and report the first public rationale-quality numbers on three of the four.

---

## 2. Method

### 2.1 SCoRD: Self-Consistency Rationale Distillation

**Intuition.** Standard rationale distillation (Hsieh et al. 2023; Chen et al. 2024) trains the student on a single teacher rationale per example. On a 5.6k-row dataset this wastes teacher capacity and gives no mechanism to filter noisy rationales. SCoRD generates many, keeps the self-consistent ones, and weights them by consensus.

**Procedure (one-time preprocessing):**

For each training example `(statement_i, label_i, human_rationale_i)`:

1. **Sample k=8 rationales** from teacher (Llama-3.1-405B-Instruct) with temperature 0.7, top-p 0.95, max_tokens 80, using a post-thinking JSON prompt.
2. **Consistency filter.** Keep only rationales whose teacher-predicted label matches `label_i`. Call the surviving set `R_i`.
3. **Confidence weight.** `w_i = |R_i| / k`. If `|R_i| = 0`, weight stays 0 and the example falls back to the human rationale for training.
4. **Multi-target training set.** Concatenate each surviving rationale with the human rationale to form a rationale pool; during student fine-tuning, sample one rationale per epoch per example (acts as rationale augmentation).

**Loss.** Causal-LM loss on `<LABEL> <RATIONALE>` sequences (post-thinking, matching the paper's Chen et al. 2024 protocol), weighted by `w_i`:

```
L = - Σ_i w_i · log p_θ(label_i, rationale_sampled | statement_i, entities_i)
```

**Design rationale:** signal amplification on small data, implicit denoising of high-disagreement examples (paper reports annotator κ < 0.5), and a soft lower bound (human rationale fallback preserves the paper's setup).

### 2.2 CEGR: Clinical-Entity-Grounded Rationale conditioning

**Intuition.** The paper's Error Analysis (Appendix E) shows the best model is confounded by surface-level keywords. CEGR forces rationales to cite extracted medical entities, making grounding structural rather than incidental.

**Procedure:**

1. **Entity extraction (offline).** scispaCy `en_core_sci_scibert` + `EntityLinker(linker_name="umls", resolve_abbreviations=True)` over every row.
2. **Filter.** UMLS similarity ≥ 0.85, semantic type ∈ {Disease or Syndrome, Sign or Symptom, Pharmacologic Substance, Therapeutic or Preventive Procedure, Diagnostic Procedure, Body Part Organ or Organ Component, Clinical Attribute}.
3. **Input augmentation.** Student prompt:
   ```
   Statement: <text>
   Clinical entities: [<mention>:<semantic_type>, ...]
   Task: Predict sentiment (POS/NEU/NEG) and explain citing the entities above.
   ```
4. **Grounding loss (ablated on/off).** Auxiliary regex-match reward: penalize generations that cite zero of the listed entity surface forms. Weight `λ_ground = 0.1`.
5. **Cross-lingual variant.** scispaCy/UMLS is English-only; for FR/DE/ZH use Stanza biomedical NER; for VI declare limitation and report SCoRD-only cross-lingual results.

### 2.3 Composition (the 2×2 ablation)

| | w/o CEGR | w/ CEGR |
|---|---|---|
| **w/o SCoRD** | C1 — baseline (reproduces paper's rationale-FT setting) | C2 (λ=0) / C3 (λ=0.1) |
| **w/ SCoRD** | C4 | C5 (λ=0) / **C6 (λ=0.1) — full method, headline** |

### 2.4 Students

| Role | Model | Training |
|---|---|---|
| Headline | Qwen2.5-7B-Instruct | LoRA r=16 on q/k/v/o projections |
| Matched-size (apples-to-apples vs paper) | Mistral-7B-v0.1 | LoRA r=16 |
| Scale probe | Mistral-NeMo-12B-Instruct | LoRA r=16 |

---

## 3. Data Pipeline

### 3.1 Source (already in repository root)

| File | Rows | Columns |
|---|---|---|
| `train-dataset.csv` | 5,611 | statement, sentiment, rationale |
| `test-dataset.csv` | 2,189 | statement, sentiment, rationale |

Label distribution matches paper Table 1 (Train ≈ 50/30/20 Neu/Neg/Pos; Test ≈ 44/32/20). Imbalance → macro-F1 is the primary metric.

### 3.2 Stages (reproducible from `pipeline.py`)

**Stage 0 — Validation & splits.** Row-count verification, deduplication on `statement`, leakage check across splits. Carve a stratified 10% dev split from train → train 5,050 / dev 561 / test 2,189. **All hyperparameter tuning happens on dev only.** Output: `data/splits/{train,dev,test}.parquet`.

**Stage 1 — Entity extraction (CEGR).** scispaCy + UMLS linker over all rows. Filter by semantic type and similarity ≥ 0.85. Store `entities` column as list of `{mention, CUI, semantic_type}`. Manual precision audit of 50 random rows. Output: `data/entities/{train,dev,test}.parquet`.

**Stage 2 — Teacher rationale generation (SCoRD).** Llama-3.1-405B-Instruct via Together AI or Fireworks, k=8 samples per train+dev row (test never seen by teacher). Budget ~$30–50. All outputs logged with seed + prompt hash. Output: `data/teacher/train_rationales.parquet`.

**Stage 3 — Consistency filter & weighting.** Group by example_id, keep matching-label rationales, compute `w_i = |surviving|/8`. Report distribution of `w_i` and its correlation with original-annotator disagreement (where available). Output: `data/scord/train_final.parquet`.

**Stage 4 — Cross-lingual data.** Download FR/DE/ZH (Simplified)/VI test splits from `leduckhai/Sentiment-Reasoning` on Hugging Face. Language-appropriate biomedical NER (Stanza biomedical for FR/DE/ZH; VI declared as a limitation unless adequate NER exists). **Teacher is not run on non-English data** — cross-lingual is strictly zero-shot transfer.

### 3.3 Reproducibility

All API calls logged (`logs/teacher_generations.jsonl` with seed, model ID, prompt hash). Single `make data` rebuilds from raw CSVs + one API key. Raw teacher generations released alongside code (Llama 3.1 community license is permissive).

---

## 4. Experimental Design

### 4.1 Model matrix

**Reproduction tier (must-have, validates the pipeline):**
- BERT-base label-only
- Mistral-7B-v0.1 label-only
- Mistral-7B-v0.1 + human-rationale

**Exit criterion:** reproduce within ±0.5% macro-F1 of paper's Table 8. If we cannot, stop and debug for up to 1 week before proceeding. Likely causes to investigate: tokenizer mismatch, post-thinking prompt formatting, label-id mapping, LoRA-vs-full-FT gap.

**Modern-backbones tier (contribution 1):**
- BioClinicalBERT, PubMedBERT (both 110M, classification heads)
- Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Mistral-NeMo-12B-Instruct
- Each in Label-only and Label+human-rationale settings → 10 runs × 3 seeds = **30 runs**

**Method tier (contribution 2) — 2×2 ablation on Qwen2.5-7B headline student:**
- C1 through C6 (six cells) × 3 seeds = **18 runs**

**Matched-size claim:**
- Mistral-7B-v0.1 + SCoRD + CEGR (λ=0.1) × 3 seeds = **3 runs**

**Scale probe:**
- Mistral-NeMo-12B + SCoRD + CEGR × 3 seeds = **3 runs**

**Total: ~54 training runs.** ≈150–250 GPU-hours on 2–8× A100 80GB.

### 4.2 Training hyperparameters (fixed)

| Hparam | Value |
|---|---|
| LoRA rank (decoders) | 16 on q/k/v/o |
| LR | 2e-4 (LoRA) / 2e-5 (encoder full-FT) |
| Effective batch size | 16 |
| Epochs | 5, early-stop on dev macro-F1, patience 1 |
| Warmup | 5% |
| Max seq len | 512 |
| Optimizer | AdamW, bf16 |
| Seeds | {42, 1337, 2024} |

No hyperparameter search on the test set; all tuning on dev.

### 4.3 Significance testing

- Mean ± std over 3 seeds.
- Paired bootstrap test (10,000 resamples) on test predictions, SCoRD+CEGR vs. strongest baseline, α = 0.05.
- p-values reported in main table.

### 4.4 Pre-committed pivot rule

After training cells C1 and C6 on 2 of 3 seeds, compute dev-set macro-F1. **If `mean(C6) − mean(C1) < 0.5 percentage points` (i.e., absolute macro-F1 improvement below 0.005) on dev, stop the method track** and pivot to a negative-result framing: headline becomes "definitive English benchmark + first rationale-quality evaluation + negative result on SCoRD+CEGR" (workshop-tier). Both positive-path and pivot-path drafts will be scaffolded before results are seen. No selective reporting.

### 4.5 Compute budget

- ~250 GPU-hours (A100 80GB equivalent).
- ~$50 teacher API.
- Feasible on 2–8× A100/H100 rig over ~2 weeks of wall clock.

---

## 5. Evaluation Protocol

### 5.1 Classification metrics

Accuracy, macro-F1, per-class F1 (Neg/Neu/Pos). Mean ± std over 3 seeds. Paired bootstrap vs. paper's Mistral-7B+rationale row.

### 5.2 Rationale quality — automatic

| Metric | Tool |
|---|---|
| ROUGE-{1,2,L,Lsum} | `rouge_score` |
| BERTScore F1 (roberta-large) | `bert-score` |

Reported for every Label+Rationale model. This becomes the first English-side version of the paper's Table 3.

### 5.3 LLM-judge faithfulness

- **Judge:** Claude Opus 4.6 (one fixed judge, fixed prompt, fixed seed, fully logged).
- **Rubric (1–5 each):** transcript faithfulness, label support, clinical plausibility.
- **Sample:** 300 test examples stratified by true label; identical sample across all models.
- **Judge validation:** authors hand-rate 50 gold items; require judge-author Spearman ρ ≥ 0.6 or the LLM-judge section is dropped.
- **Report:** means per dimension per model + pairwise win-rates.

### 5.4 Causal-perturbation faithfulness (novel)

For each test example:
1. Run model, record prediction `ŷ`.
2. Parse generated rationale for entity mentions.
3. Mask those mentions in the input statement.
4. Re-run model on masked input, record `ŷ'`.
5. Record flip `ŷ ≠ ŷ'`.

**Aggregate metrics:**
- **Faithfulness Rate** — fraction of examples where masking cited entities flips the prediction.
- **Sufficiency Rate** — fraction where feeding only the cited entities gives the same prediction.
- **ERASER Comprehensiveness** — for cross-paper comparability (DeYoung et al. 2020).

CEGR's hypothesis: rationales must cite entities → entity masking is a clean intervention → CEGR rationales should have a *higher* Faithfulness Rate than baseline rationales.

### 5.5 Cross-lingual transfer

Zero-shot evaluation of the English-trained SCoRD+CEGR model on FR/DE/ZH/VI test splits. Report classification metrics + ROUGE/BERTScore against target-language human rationales. Entity-extraction recall per language reported in Appendix as a diagnostic.

---

## 6. Risks & Mitigations

| # | Risk | Lik. | Impact | Mitigation |
|---|---|---|---|---|
| 1 | Can't reproduce paper's Mistral-7B+rationale number | Med | Critical | Hard reproduction gate; 1 week debug budget; contact authors if needed |
| 2 | SCoRD+CEGR beats baseline by <0.5% | Med | High | Pre-committed pivot rule; negative-result paper still publishable |
| 3 | Teacher produces low-quality healthcare rationales | Low | Med | Spot-check 100 outputs; fallback to Qwen2.5-72B |
| 4 | LLM-judge bias | Med | Med | Pre-registered author-judge agreement check; report raw scores |
| 5 | scispaCy+UMLS recall low on informal healthcare speech | Med | Med | Manual precision audit; optional Stanza fallback |
| 6 | Cross-lingual entity linking fails for VI/ZH | High | Low | Pre-declared: entity-recall <40% → report SCoRD-only for that language |
| 7 | Data leakage: teacher trained on HF dataset | Low | High | Memorization probe with truncated statements; report in Appendix |
| 8 | Test-set overfitting via repeated runs | Low | Critical | Dev-only tuning; test touched once per model; pre-registered model list |

---

## 7. Timeline (8-week solo plan)

| Week | Milestone | Exit criterion |
|---|---|---|
| 1 | Data pipeline stages 0–1 + OSF pre-registration | `data/entities/*.parquet` exists, entity precision ≥ 85%, OSF registered |
| 2 | Reproduction tier | Within ±0.5% macro-F1 of paper Table 8 |
| 3 | Modern-backbones tier (30 runs) | Results table v1 |
| 4 | Teacher generation + SCoRD filter (stages 2–3) | `data/scord/train_final.parquet` + `w_i` distribution |
| 5 | 2×2 ablation C1–C6, 2 seeds → **pivot decision** | Go / pivot decision made |
| 6 | 3rd seed + matched-size + scale probe | All 54 runs done |
| 7 | Evaluation: ROUGE, BERTScore, LLM-judge, causal-perturbation, cross-lingual | All result tables final |
| 8 | Paper drafting + internal review + submission | Findings-ready draft |

---

## 8. Governance, Ethics, Licensing

- **Dataset license.** Sentiment Reasoning dataset is published on Hugging Face under its own license; we comply and cite Nguyen et al. (2024). We redistribute no raw statements — only our derived artifacts (entity annotations, teacher rationales, model checkpoints).
- **PII / patient data.** Source audio was drawn from publicly broadcast medical discussion programs (VietMed); statements are already public. No new PII is introduced.
- **Clinical-use disclaimer.** Models in this work are for research only. The paper will include an explicit "not for clinical decision support" statement in the Ethics section and model card.
- **Code license.** Apache-2.0.
- **Model checkpoint license.** Inherited from the student backbone (Qwen2.5 Community, Mistral Apache-2.0, Mistral-NeMo Apache-2.0). LoRA adapters released under Apache-2.0.
- **Teacher generations.** Released under Llama 3.1 Community License terms. We mark clearly which data is derived from which teacher.
- **LLM-judge outputs.** Released under the project's Apache-2.0 license; we do not claim ownership of Claude Opus outputs but share them per Anthropic's usage terms.
- **Pre-registration.** The exact model list, hyperparameter set, pivot rule, and evaluation protocol will be registered on OSF before any method-tier run begins (Week 1). Any deviation from the pre-registration will be disclosed in the paper.

---

## 9. Open questions for the author(s)

- **Author list and affiliation.** Not set in this design; to be resolved before OSF registration.
- **GPU access confirmation.** Design assumes 2–8× A100 80GB for ≥2 contiguous weeks. Needs confirmation of scheduler availability.
- **API budget approval.** ~$50 Together/Fireworks + ~$30 Anthropic API needs a funding source.
- **Hugging Face dataset download for FR/DE/ZH/VI** — confirm no regional access restrictions.

These are tracked as pre-flight items for Week 0.
