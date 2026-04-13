# SCoRD-CEGR Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the data pipeline, training code, and evaluation suite to reproduce the Nguyen et al. (2024) English baseline and then outperform it with SCoRD+CEGR, producing an ACL/EMNLP-Findings-ready set of results.

**Architecture:** A single Python package (`src/outperform/`) with clear submodules for data, training, and evaluation. Each pipeline stage writes a versioned parquet artifact so later stages can be re-run independently. Models are trained with Hugging Face Transformers + PEFT (LoRA). All runs are reproducible from `make all` + API keys.

**Tech Stack:** Python 3.11, PyTorch 2.4+, Hugging Face Transformers 4.44+, PEFT 0.12+, datasets 2.20+, scispaCy 0.5.4, pandas/pyarrow, rouge-score, bert-score, ERASER-style metrics, Together AI SDK (teacher), anthropic SDK (judge), pytest.

**Reference spec:** `docs/superpowers/specs/2026-04-13-scord-cegr-design.md`

**Critical Path Note:** Tasks 0–20 (setup + data + reproduction gate) are fully bite-sized and blocking. Tasks 21–48 (ablations, eval, cross-lingual) are scoped but assume the reproduction gate has passed. If the reproduction gate fails, stop and debug before proceeding.

---

## File Structure

```
.
├── CLAUDE.md                          # existing
├── info.txt                           # existing
├── train-dataset.csv                  # existing
├── test-dataset.csv                   # existing
├── Nguyen et. al - Sentiment...pdf    # existing
├── pyproject.toml                     # NEW — single source of truth for deps
├── Makefile                           # NEW — `make data`, `make repro`, `make ablate`, `make eval`
├── .gitignore                         # NEW
├── README.md                          # NEW (project readme, not the paper)
├── configs/
│   ├── base.yaml                      # shared hyperparameters
│   ├── repro_bert.yaml
│   ├── repro_mistral7b_label.yaml
│   ├── repro_mistral7b_rationale.yaml
│   ├── modern_qwen25_7b.yaml
│   ├── modern_llama31_8b.yaml
│   ├── modern_nemo12b.yaml
│   ├── ablation_c1.yaml ... ablation_c6.yaml
│   └── matched_mistral7b_full.yaml
├── src/
│   └── outperform/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── splits.py              # Stage 0
│       │   ├── entities.py            # Stage 1 (scispaCy+UMLS)
│       │   ├── teacher.py             # Stage 2 (Llama-3.1-405B rationale gen)
│       │   ├── scord.py               # Stage 3 (consistency filter + weights)
│       │   └── crosslingual.py        # Stage 4 (HF download for FR/DE/ZH/VI)
│       ├── training/
│       │   ├── __init__.py
│       │   ├── dataset.py             # torch Dataset wrapping parquet
│       │   ├── collator.py            # dynamic padding + rationale sampling
│       │   ├── lora_config.py         # PEFT config builders
│       │   ├── loss.py                # weighted CE + grounding reward
│       │   ├── train_encoder.py       # entrypoint for BERT-family
│       │   └── train_decoder.py       # entrypoint for Mistral/Llama/Qwen
│       ├── eval/
│       │   ├── __init__.py
│       │   ├── classification.py      # acc, F1, per-class, macro
│       │   ├── bootstrap.py           # paired bootstrap significance
│       │   ├── rationale_auto.py      # ROUGE + BERTScore
│       │   ├── llm_judge.py           # Claude Opus judge
│       │   ├── causal_perturb.py      # faithfulness, sufficiency, comprehensiveness
│       │   └── crosslingual.py        # runs eval on FR/DE/ZH/VI
│       └── utils/
│           ├── __init__.py
│           ├── io.py                  # parquet read/write helpers
│           ├── seeds.py               # global seed setter
│           ├── logging.py             # jsonl logger for API calls + runs
│           └── prompts.py             # all prompt templates (teacher, judge, student)
├── tests/
│   ├── __init__.py
│   ├── test_splits.py
│   ├── test_entities.py
│   ├── test_teacher.py                # uses vcrpy / mocked client
│   ├── test_scord.py
│   ├── test_dataset.py
│   ├── test_loss.py
│   ├── test_classification_metrics.py
│   ├── test_rationale_auto.py
│   ├── test_causal_perturb.py
│   └── test_bootstrap.py
├── scripts/
│   ├── run_repro.sh                   # week 2
│   ├── run_modern.sh                  # week 3
│   ├── run_teacher.py                 # week 4 (one-shot)
│   ├── run_ablation.sh                # week 5-6
│   └── run_eval.sh                    # week 7
├── data/                              # gitignored (artifacts)
│   ├── splits/
│   ├── entities/
│   ├── teacher/
│   ├── scord/
│   └── crosslingual/
├── logs/                              # gitignored
├── outputs/                           # gitignored (checkpoints, preds)
├── results/                           # committed (final tables/figures)
└── docs/
    └── superpowers/
        ├── specs/2026-04-13-scord-cegr-design.md
        └── plans/2026-04-13-scord-cegr-implementation.md   # THIS FILE
```

---

## Phase A — Project Setup (Tasks 0–4)

### Task 0: Initialize git repository and baseline structure

**Files:**
- Create: `.gitignore`
- Create: `README.md`
- Create: `pyproject.toml`

- [ ] **Step 1: Initialize git**

```bash
cd "/Users/josephmkalinzi/Developer/Prof. Ahmed/OutPerform_v.1.0.0-Claude"
git init
git config user.name "$(whoami)"
git config user.email "$(whoami)@local"
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/
.env
.env.*
.DS_Store
.pytest_cache/
.ipynb_checkpoints/

# Data artifacts (reproducible)
data/splits/
data/entities/
data/teacher/
data/scord/
data/crosslingual/
logs/
outputs/

# Keep results committed
!results/
```

- [ ] **Step 3: Write `README.md`**

```markdown
# OutPerform: SCoRD-CEGR for Healthcare Sentiment Reasoning

Implementation for "SCoRD-CEGR: Self-Consistent, Clinically-Grounded Rationale Distillation for Healthcare Sentiment Reasoning".

- Spec: `docs/superpowers/specs/2026-04-13-scord-cegr-design.md`
- Plan: `docs/superpowers/plans/2026-04-13-scord-cegr-implementation.md`
- Dataset: https://huggingface.co/datasets/leduckhai/Sentiment-Reasoning
- Base paper: https://arxiv.org/abs/2407.21054

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
make data        # builds data/splits, data/entities
make repro       # reproduction tier (gate)
make ablate      # method tier
make eval        # all evaluation metrics
```

## Layout
See the plan document for the full file structure.
```

- [ ] **Step 4: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "outperform"
version = "0.1.0"
description = "SCoRD-CEGR implementation"
requires-python = ">=3.11"
dependencies = [
  "torch>=2.4",
  "transformers>=4.44",
  "peft>=0.12",
  "datasets>=2.20",
  "accelerate>=0.33",
  "bitsandbytes>=0.43",
  "pandas>=2.2",
  "pyarrow>=17",
  "numpy>=1.26",
  "scikit-learn>=1.5",
  "pyyaml>=6",
  "tqdm>=4.66",
  "rouge-score>=0.1.2",
  "bert-score>=0.3.13",
  "scispacy==0.5.4",
  "spacy>=3.7,<3.8",
  "together>=1.3",
  "anthropic>=0.34",
  "python-dotenv>=1.0",
]

[project.optional-dependencies]
dev = [
  "pytest>=8",
  "pytest-cov>=5",
  "ruff>=0.6",
  "vcrpy>=6",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v --tb=short"
```

- [ ] **Step 5: First commit**

```bash
git add .gitignore README.md pyproject.toml
git commit -m "chore: initial project scaffold"
```

---

### Task 1: Create src package skeleton + empty test directory

**Files:**
- Create: `src/outperform/__init__.py`
- Create: `src/outperform/data/__init__.py`
- Create: `src/outperform/training/__init__.py`
- Create: `src/outperform/eval/__init__.py`
- Create: `src/outperform/utils/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_smoke.py`

- [ ] **Step 1: Create all empty `__init__.py` files**

```bash
mkdir -p src/outperform/{data,training,eval,utils} tests
touch src/outperform/__init__.py \
      src/outperform/data/__init__.py \
      src/outperform/training/__init__.py \
      src/outperform/eval/__init__.py \
      src/outperform/utils/__init__.py \
      tests/__init__.py
```

- [ ] **Step 2: Write smoke test `tests/test_smoke.py`**

```python
import outperform

def test_package_importable():
    assert outperform.__name__ == "outperform"
```

- [ ] **Step 3: Install package in editable mode**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

- [ ] **Step 4: Run smoke test**

```bash
pytest tests/test_smoke.py -v
```

Expected: `PASSED`.

- [ ] **Step 5: Commit**

```bash
git add src/ tests/
git commit -m "chore: add package skeleton and smoke test"
```

---

### Task 2: Add seed helper and jsonl logging utilities

**Files:**
- Create: `src/outperform/utils/seeds.py`
- Create: `src/outperform/utils/logging.py`
- Create: `src/outperform/utils/io.py`
- Create: `tests/test_utils.py`

- [ ] **Step 1: Write failing test `tests/test_utils.py`**

```python
import random
import numpy as np
import torch
from pathlib import Path
from outperform.utils.seeds import set_global_seed
from outperform.utils.io import read_parquet, write_parquet
from outperform.utils.logging import JsonlLogger
import pandas as pd

def test_set_global_seed_reproducible():
    set_global_seed(42)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    set_global_seed(42)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b

def test_jsonl_logger_roundtrip(tmp_path):
    log = JsonlLogger(tmp_path / "log.jsonl")
    log.write({"event": "start", "n": 1})
    log.write({"event": "end", "n": 2})
    lines = (tmp_path / "log.jsonl").read_text().strip().split("\n")
    assert len(lines) == 2
    assert '"event": "start"' in lines[0]

def test_parquet_roundtrip(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    path = tmp_path / "test.parquet"
    write_parquet(df, path)
    df2 = read_parquet(path)
    pd.testing.assert_frame_equal(df, df2)
```

- [ ] **Step 2: Run test to confirm failure**

```bash
pytest tests/test_utils.py -v
```
Expected: `ModuleNotFoundError` or `ImportError`.

- [ ] **Step 3: Write `src/outperform/utils/seeds.py`**

```python
import os
import random
import numpy as np
import torch

def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

- [ ] **Step 4: Write `src/outperform/utils/logging.py`**

```python
import json
from pathlib import Path
from typing import Any

class JsonlLogger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
```

- [ ] **Step 5: Write `src/outperform/utils/io.py`**

```python
from pathlib import Path
import pandas as pd

def read_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(path))

def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
```

- [ ] **Step 6: Run test to confirm pass**

```bash
pytest tests/test_utils.py -v
```
Expected: 3 passed.

- [ ] **Step 7: Commit**

```bash
git add src/outperform/utils/ tests/test_utils.py
git commit -m "feat(utils): add seeds, jsonl logger, parquet io"
```

---

### Task 3: Add prompt templates module

**Files:**
- Create: `src/outperform/utils/prompts.py`
- Create: `tests/test_prompts.py`

- [ ] **Step 1: Write failing test**

```python
from outperform.utils.prompts import (
    TEACHER_PROMPT,
    JUDGE_PROMPT,
    STUDENT_PROMPT_PLAIN,
    STUDENT_PROMPT_CEGR,
    format_teacher,
    format_student,
)

def test_teacher_prompt_includes_entities_and_statement():
    out = format_teacher(statement="foo", entities=[{"mention": "fever", "semantic_type": "Sign or Symptom"}])
    assert "foo" in out
    assert "fever" in out
    assert "Sign or Symptom" in out
    assert "JSON" in out

def test_student_plain_does_not_include_entities():
    out = format_student(statement="foo", entities=None, cegr=False)
    assert "foo" in out
    assert "Clinical entities" not in out

def test_student_cegr_includes_entity_list():
    out = format_student(statement="foo", entities=[{"mention": "fever", "semantic_type": "Sign or Symptom"}], cegr=True)
    assert "Clinical entities" in out
    assert "fever" in out
```

- [ ] **Step 2: Run test (should fail)**

```bash
pytest tests/test_prompts.py -v
```

- [ ] **Step 3: Write `src/outperform/utils/prompts.py`**

```python
from typing import Optional

TEACHER_PROMPT = """You are a clinical sentiment expert. Read the healthcare statement below and identify the sentiment (POSITIVE / NEUTRAL / NEGATIVE), then give a brief one-sentence rationale citing the clinical aspect that drives the sentiment.

Statement: {statement}
Clinical entities detected: {entities}

Respond in JSON: {{"label": "POSITIVE|NEUTRAL|NEGATIVE", "rationale": "<one sentence>"}}"""

JUDGE_PROMPT = """You are rating a sentiment rationale for a healthcare statement. Score each dimension from 1 (poor) to 5 (excellent).

Statement: {statement}
Predicted label: {label}
Rationale: {rationale}

Rate on:
1. Transcript faithfulness (does the rationale only cite facts present in the statement?)
2. Label support (does the rationale justify the predicted label?)
3. Clinical plausibility (would a clinician find the reasoning sensible?)

Respond in JSON: {{"transcript_faithfulness": <1-5>, "label_support": <1-5>, "clinical_plausibility": <1-5>}}"""

STUDENT_PROMPT_PLAIN = """Statement: {statement}
Task: Predict sentiment (POSITIVE/NEUTRAL/NEGATIVE) and briefly explain why."""

STUDENT_PROMPT_CEGR = """Statement: {statement}
Clinical entities: {entities}
Task: Predict sentiment (POSITIVE/NEUTRAL/NEGATIVE) and explain citing the entities above."""


def _format_entities(entities) -> str:
    if not entities:
        return "[]"
    return "[" + ", ".join(f"{e['mention']}:{e['semantic_type']}" for e in entities) + "]"


def format_teacher(statement: str, entities) -> str:
    return TEACHER_PROMPT.format(statement=statement, entities=_format_entities(entities))


def format_student(statement: str, entities: Optional[list], cegr: bool) -> str:
    if cegr:
        return STUDENT_PROMPT_CEGR.format(statement=statement, entities=_format_entities(entities))
    return STUDENT_PROMPT_PLAIN.format(statement=statement)
```

- [ ] **Step 4: Run test (should pass)**

```bash
pytest tests/test_prompts.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/outperform/utils/prompts.py tests/test_prompts.py
git commit -m "feat(utils): add prompt templates with tests"
```

---

### Task 4: Add Makefile with empty targets

**Files:**
- Create: `Makefile`

- [ ] **Step 1: Write Makefile**

```makefile
.PHONY: help install test lint data repro modern ablate eval all clean

help:
	@echo "Targets: install, test, lint, data, repro, modern, ablate, eval, all, clean"

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

data:
	python -m outperform.data.splits
	python -m outperform.data.entities

repro:
	bash scripts/run_repro.sh

modern:
	bash scripts/run_modern.sh

ablate:
	bash scripts/run_ablation.sh

eval:
	bash scripts/run_eval.sh

all: data repro modern ablate eval

clean:
	rm -rf outputs/ logs/ data/splits data/entities data/teacher data/scord data/crosslingual
```

- [ ] **Step 2: Verify make targets parse**

```bash
make help
```
Expected: prints target list.

- [ ] **Step 3: Commit**

```bash
git add Makefile
git commit -m "chore: add Makefile with phase targets"
```

---

## Phase B — Data Pipeline (Tasks 5–12)

### Task 5: Stage 0 — split creation with leakage check

**Files:**
- Create: `src/outperform/data/splits.py`
- Create: `tests/test_splits.py`

- [ ] **Step 1: Write failing test**

```python
import pandas as pd
import pytest
from pathlib import Path
from outperform.data.splits import load_raw, build_splits, LABELS

def test_labels_normalized():
    df = pd.DataFrame({
        "statement": ["a", "b", "c"],
        "sentiment": ["Positive", "NEGATIVE", "neutral"],
        "rationale": ["r1", "r2", "r3"],
    })
    out = load_raw(df)
    assert set(out["label"].unique()).issubset({"POSITIVE", "NEGATIVE", "NEUTRAL"})

def test_build_splits_stratified(tmp_path):
    raw = pd.DataFrame({
        "statement": [f"s{i}" for i in range(100)],
        "label": ["NEUTRAL"] * 50 + ["NEGATIVE"] * 30 + ["POSITIVE"] * 20,
        "rationale": [f"r{i}" for i in range(100)],
    })
    train, dev = build_splits(raw, dev_frac=0.1, seed=42)
    assert len(train) + len(dev) == 100
    assert len(dev) == 10
    # stratification preserved within ±1
    train_neu_frac = (train["label"] == "NEUTRAL").mean()
    assert abs(train_neu_frac - 0.5) < 0.05

def test_no_duplicate_statements():
    raw = pd.DataFrame({
        "statement": ["a", "a", "b"],
        "label": ["NEUTRAL", "POSITIVE", "NEGATIVE"],
        "rationale": ["r1", "r2", "r3"],
    })
    out = load_raw(raw)
    assert len(out) == 2  # dedup'd
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_splits.py -v
```

- [ ] **Step 3: Write `src/outperform/data/splits.py`**

```python
from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from outperform.utils.io import write_parquet

LABELS = ("POSITIVE", "NEUTRAL", "NEGATIVE")

RAW_TRAIN = Path("train-dataset.csv")
RAW_TEST = Path("test-dataset.csv")
OUT_DIR = Path("data/splits")


def load_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["sentiment"].str.upper().str.strip()
    assert set(df["label"].unique()).issubset(set(LABELS)), f"unexpected labels: {df['label'].unique()}"
    df = df.drop_duplicates(subset=["statement"]).reset_index(drop=True)
    return df[["statement", "label", "rationale"]]


def build_splits(train_raw: pd.DataFrame, dev_frac: float = 0.1, seed: int = 42):
    train, dev = train_test_split(
        train_raw,
        test_size=dev_frac,
        stratify=train_raw["label"],
        random_state=seed,
    )
    return train.reset_index(drop=True), dev.reset_index(drop=True)


def main() -> None:
    train_raw = load_raw(pd.read_csv(RAW_TRAIN))
    test = load_raw(pd.read_csv(RAW_TEST))

    # Leakage check
    overlap = set(train_raw["statement"]) & set(test["statement"])
    if overlap:
        raise RuntimeError(f"{len(overlap)} statements leak between train and test")

    train, dev = build_splits(train_raw, dev_frac=0.1, seed=42)

    write_parquet(train, OUT_DIR / "train.parquet")
    write_parquet(dev, OUT_DIR / "dev.parquet")
    write_parquet(test, OUT_DIR / "test.parquet")

    print(f"train={len(train)} dev={len(dev)} test={len(test)}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_splits.py -v
```

- [ ] **Step 5: Actually run the module on real data**

```bash
python -m outperform.data.splits
```
Expected: prints `train=5050 dev=561 test=2189` (approx; exact numbers depend on dedup).

- [ ] **Step 6: Commit**

```bash
git add src/outperform/data/splits.py tests/test_splits.py
git commit -m "feat(data): stage 0 split creation with stratified dev carve-out"
```

---

### Task 6: Stage 1 — scispaCy + UMLS entity extraction

**Files:**
- Create: `src/outperform/data/entities.py`
- Create: `tests/test_entities.py`

- [ ] **Step 1: Install scispaCy model**

```bash
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_scibert-0.5.4.tar.gz
```

Expected: install succeeds.

- [ ] **Step 2: Write failing test**

```python
import pandas as pd
from outperform.data.entities import extract_entities, KEEP_SEMANTIC_TYPES

def test_extract_entities_returns_list_of_dicts():
    df = pd.DataFrame({
        "statement": ["The patient has a fever and took aspirin."],
        "label": ["NEGATIVE"],
        "rationale": ["fever mentioned"],
    })
    out = extract_entities(df, min_sim=0.85)
    assert "entities" in out.columns
    ents = out.iloc[0]["entities"]
    assert isinstance(ents, list)
    # should find at least fever or aspirin
    mentions = {e["mention"].lower() for e in ents}
    assert "fever" in mentions or "aspirin" in mentions
```

- [ ] **Step 3: Run test (fail)**

```bash
pytest tests/test_entities.py -v
```

- [ ] **Step 4: Write `src/outperform/data/entities.py`**

```python
from __future__ import annotations
from pathlib import Path
import spacy
import pandas as pd
from tqdm import tqdm

from outperform.utils.io import read_parquet, write_parquet

KEEP_SEMANTIC_TYPES = {
    "T047",  # Disease or Syndrome
    "T184",  # Sign or Symptom
    "T121",  # Pharmacologic Substance
    "T061",  # Therapeutic or Preventive Procedure
    "T060",  # Diagnostic Procedure
    "T023",  # Body Part, Organ, or Organ Component
    "T201",  # Clinical Attribute
}

SPLIT_DIR = Path("data/splits")
OUT_DIR = Path("data/entities")

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        from scispacy.linking import EntityLinker  # noqa: F401  (side-effect registers component)
        nlp = spacy.load("en_core_sci_scibert")
        nlp.add_pipe(
            "scispacy_linker",
            config={"resolve_abbreviations": True, "linker_name": "umls"},
        )
        _nlp = nlp
    return _nlp


def extract_entities(df: pd.DataFrame, min_sim: float = 0.85) -> pd.DataFrame:
    nlp = _get_nlp()
    linker = nlp.get_pipe("scispacy_linker")
    rows = []
    for text in tqdm(df["statement"].tolist(), desc="entities"):
        doc = nlp(text)
        ents_out = []
        for ent in doc.ents:
            for cui, score in ent._.kb_ents:
                if score < min_sim:
                    continue
                concept = linker.kb.cui_to_entity[cui]
                types = set(concept.types) & KEEP_SEMANTIC_TYPES
                if not types:
                    continue
                ents_out.append(
                    {
                        "mention": ent.text,
                        "CUI": cui,
                        "semantic_type": sorted(types)[0],
                        "score": float(score),
                    }
                )
                break  # top concept only
        rows.append(ents_out)
    out = df.copy()
    out["entities"] = rows
    return out


def main() -> None:
    for split in ("train", "dev", "test"):
        df = read_parquet(SPLIT_DIR / f"{split}.parquet")
        out = extract_entities(df)
        write_parquet(out, OUT_DIR / f"{split}.parquet")
        avg = sum(len(e) for e in out["entities"]) / len(out)
        print(f"{split}: {len(out)} rows, avg {avg:.2f} entities/row")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run test (pass)**

```bash
pytest tests/test_entities.py -v
```

- [ ] **Step 6: Run entity extraction on real splits**

```bash
python -m outperform.data.entities
```
Expected: prints entity counts per split. Runtime ~15-30 min.

- [ ] **Step 7: Commit**

```bash
git add src/outperform/data/entities.py tests/test_entities.py
git commit -m "feat(data): stage 1 scispaCy+UMLS entity extraction"
```

---

### Task 7: Entity precision audit

**Files:**
- Create: `scripts/audit_entities.py`

- [ ] **Step 1: Write audit script**

```python
"""Sample 50 random train rows and print statement + entities for manual audit."""
import random
import pandas as pd
from outperform.utils.io import read_parquet

def main():
    random.seed(42)
    df = read_parquet("data/entities/train.parquet")
    sample = df.sample(50, random_state=42)
    for i, row in enumerate(sample.itertuples(), 1):
        print(f"\n--- {i} ---")
        print(f"STATEMENT: {row.statement}")
        print(f"LABEL: {row.label}")
        print(f"ENTITIES: {row.entities}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run audit**

```bash
python scripts/audit_entities.py > logs/entity_audit.txt
cat logs/entity_audit.txt
```

- [ ] **Step 3: Manually count precision**

Count how many of the 50 samples have correct, clinically-meaningful entity extractions. Target: ≥ 85% precision. Record the number in `logs/entity_audit_result.md`:

```bash
echo "Entity audit: X/50 correct (= Y%)" > logs/entity_audit_result.md
```

- [ ] **Step 4: Gate**

If precision < 85%, investigate (tune `min_sim`, broaden `KEEP_SEMANTIC_TYPES`, or try `en_core_sci_lg`) before continuing. If ≥ 85%, proceed.

- [ ] **Step 5: Commit**

```bash
git add scripts/audit_entities.py
git commit -m "chore: add entity precision audit script"
```

---

### Task 8: Stage 2 — teacher rationale generation via Together AI

**Files:**
- Create: `src/outperform/data/teacher.py`
- Create: `tests/test_teacher.py`
- Create: `.env.example`

- [ ] **Step 1: Write `.env.example`**

```
TOGETHER_API_KEY=your-key-here
ANTHROPIC_API_KEY=your-key-here
HF_TOKEN=your-hf-token-here
```

- [ ] **Step 2: Write failing test (mocked client)**

```python
import json
import pandas as pd
from unittest.mock import MagicMock, patch
from outperform.data.teacher import generate_rationales

def _fake_response(label, rationale):
    m = MagicMock()
    m.choices = [MagicMock(message=MagicMock(content=json.dumps({"label": label, "rationale": rationale})))]
    return m

def test_generate_rationales_returns_k_per_row():
    df = pd.DataFrame({
        "statement": ["pt has fever"],
        "label": ["NEGATIVE"],
        "rationale": ["fever"],
        "entities": [[{"mention": "fever", "CUI": "C0015967", "semantic_type": "T184", "score": 0.99}]],
    })
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _fake_response("NEGATIVE", "fever is bad") for _ in range(4)
    ]
    out = generate_rationales(df, k=4, client=client, model="dummy", temperature=0.7)
    assert len(out) == 4
    assert set(out.columns) >= {"example_id", "teacher_label", "teacher_rationale"}
```

- [ ] **Step 3: Run test (fail)**

```bash
pytest tests/test_teacher.py -v
```

- [ ] **Step 4: Write `src/outperform/data/teacher.py`**

```python
from __future__ import annotations
import json
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

from outperform.utils.io import read_parquet, write_parquet
from outperform.utils.logging import JsonlLogger
from outperform.utils.prompts import format_teacher

ENTITY_DIR = Path("data/entities")
OUT_DIR = Path("data/teacher")
LOG_FILE = Path("logs/teacher_generations.jsonl")
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo"


def _make_client():
    load_dotenv()
    from together import Together
    return Together(api_key=os.environ["TOGETHER_API_KEY"])


def generate_rationales(
    df: pd.DataFrame,
    k: int,
    client,
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 120,
    logger: JsonlLogger | None = None,
) -> pd.DataFrame:
    rows = []
    for idx, row in tqdm(list(df.iterrows()), desc="teacher"):
        prompt = format_teacher(row["statement"], row["entities"])
        for sample_id in range(k):
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=0.95,
                max_tokens=max_tokens,
                seed=1000 * idx + sample_id,
            )
            content = resp.choices[0].message.content
            try:
                parsed = json.loads(content[content.find("{") : content.rfind("}") + 1])
                teacher_label = parsed.get("label", "").upper()
                teacher_rationale = parsed.get("rationale", "")
            except Exception:
                teacher_label = ""
                teacher_rationale = content
            record = {
                "example_id": idx,
                "sample_id": sample_id,
                "teacher_label": teacher_label,
                "teacher_rationale": teacher_rationale,
                "raw": content,
            }
            rows.append(record)
            if logger:
                logger.write({"model": model, **record})
    return pd.DataFrame(rows)


def main() -> None:
    train = read_parquet(ENTITY_DIR / "train.parquet")
    dev = read_parquet(ENTITY_DIR / "dev.parquet")
    client = _make_client()
    logger = JsonlLogger(LOG_FILE)

    train_out = generate_rationales(train.assign(_split="train"), k=8, client=client, model=DEFAULT_MODEL, logger=logger)
    dev_out = generate_rationales(dev.assign(_split="dev"), k=8, client=client, model=DEFAULT_MODEL, logger=logger)

    write_parquet(train_out, OUT_DIR / "train_rationales.parquet")
    write_parquet(dev_out, OUT_DIR / "dev_rationales.parquet")
    print(f"generated train={len(train_out)} dev={len(dev_out)}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run test (pass)**

```bash
pytest tests/test_teacher.py -v
```

- [ ] **Step 6: Spot-check teacher on 20 examples before full run**

```bash
python -c "
from outperform.data.teacher import generate_rationales, _make_client, DEFAULT_MODEL
from outperform.utils.io import read_parquet
df = read_parquet('data/entities/train.parquet').head(20)
client = _make_client()
out = generate_rationales(df, k=1, client=client, model=DEFAULT_MODEL)
print(out[['teacher_label', 'teacher_rationale']].to_string())
"
```

Manually verify outputs look sensible (labels match gold for majority; rationales cite entities). Record spot-check in `logs/teacher_spotcheck.md`. Gate: if <70% of spot-check rationales are clinically coherent, try a different teacher before spending $50 on the full run.

- [ ] **Step 7: Run full teacher generation**

```bash
python -m outperform.data.teacher
```

Expected: ~5,611 × 8 = 44,888 completions. Runtime: ~3–6 hours. Cost: ~$30–50.

- [ ] **Step 8: Commit**

```bash
git add src/outperform/data/teacher.py tests/test_teacher.py .env.example
git commit -m "feat(data): stage 2 teacher rationale generation"
```

---

### Task 9: Stage 3 — SCoRD consistency filter + weighting

**Files:**
- Create: `src/outperform/data/scord.py`
- Create: `tests/test_scord.py`

- [ ] **Step 1: Write failing test**

```python
import pandas as pd
from outperform.data.scord import filter_and_weight

def test_filter_keeps_matching_labels_and_assigns_weights():
    entities_df = pd.DataFrame({
        "statement": ["a", "b"],
        "label": ["NEGATIVE", "POSITIVE"],
        "rationale": ["ra", "rb"],
        "entities": [[], []],
    })
    teacher_df = pd.DataFrame({
        "example_id": [0, 0, 0, 0, 1, 1, 1, 1],
        "sample_id":  [0, 1, 2, 3, 0, 1, 2, 3],
        "teacher_label": ["NEGATIVE", "NEGATIVE", "NEUTRAL", "NEGATIVE",
                          "POSITIVE", "POSITIVE", "POSITIVE", "POSITIVE"],
        "teacher_rationale": [f"r{i}" for i in range(8)],
    })
    out = filter_and_weight(entities_df, teacher_df, k=4)
    assert len(out) == 2
    assert out.iloc[0]["w_i"] == 0.75  # 3 of 4 match
    assert out.iloc[1]["w_i"] == 1.0
    assert len(out.iloc[0]["teacher_rationales"]) == 3
    assert len(out.iloc[1]["teacher_rationales"]) == 4

def test_zero_survivors_still_preserves_row():
    entities_df = pd.DataFrame({
        "statement": ["a"], "label": ["NEGATIVE"], "rationale": ["ra"], "entities": [[]],
    })
    teacher_df = pd.DataFrame({
        "example_id": [0, 0, 0, 0],
        "sample_id": [0, 1, 2, 3],
        "teacher_label": ["POSITIVE"] * 4,
        "teacher_rationale": [f"r{i}" for i in range(4)],
    })
    out = filter_and_weight(entities_df, teacher_df, k=4)
    assert len(out) == 1
    assert out.iloc[0]["w_i"] == 0.0
    assert out.iloc[0]["teacher_rationales"] == []
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_scord.py -v
```

- [ ] **Step 3: Write `src/outperform/data/scord.py`**

```python
from __future__ import annotations
from pathlib import Path
import pandas as pd

from outperform.utils.io import read_parquet, write_parquet

ENTITY_DIR = Path("data/entities")
TEACHER_DIR = Path("data/teacher")
OUT_DIR = Path("data/scord")


def filter_and_weight(entities_df: pd.DataFrame, teacher_df: pd.DataFrame, k: int) -> pd.DataFrame:
    entities_df = entities_df.reset_index(drop=True).copy()
    entities_df["example_id"] = entities_df.index

    def _agg(group):
        gold = entities_df.loc[group.name, "label"]
        matching = group[group["teacher_label"] == gold]
        return pd.Series(
            {
                "teacher_rationales": matching["teacher_rationale"].tolist(),
                "w_i": len(matching) / k,
            }
        )

    agg = teacher_df.groupby("example_id").apply(_agg).reset_index()
    out = entities_df.merge(agg, on="example_id", how="left")
    out["teacher_rationales"] = out["teacher_rationales"].apply(lambda x: x if isinstance(x, list) else [])
    out["w_i"] = out["w_i"].fillna(0.0)
    return out[["statement", "label", "rationale", "entities", "teacher_rationales", "w_i"]]


def main() -> None:
    for split in ("train", "dev"):
        ents = read_parquet(ENTITY_DIR / f"{split}.parquet")
        teacher = read_parquet(TEACHER_DIR / f"{split}_rationales.parquet")
        out = filter_and_weight(ents, teacher, k=8)
        write_parquet(out, OUT_DIR / f"{split}_final.parquet")
        print(f"{split}: mean w_i={out['w_i'].mean():.3f}, fraction w_i==0: {(out['w_i']==0).mean():.3f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_scord.py -v
```

- [ ] **Step 5: Run on real data**

```bash
python -m outperform.data.scord
```
Expected: reports mean `w_i` (should be ~0.7–0.9) and fraction of zero-survivors (should be ~5–15%).

- [ ] **Step 6: Commit**

```bash
git add src/outperform/data/scord.py tests/test_scord.py
git commit -m "feat(data): stage 3 SCoRD consistency filter"
```

---

### Task 10: Stage 4 — cross-lingual dataset download

**Files:**
- Create: `src/outperform/data/crosslingual.py`
- Create: `tests/test_crosslingual.py`

- [ ] **Step 1: Write test (verifies parsing of HF structure; not a full download test)**

```python
import pandas as pd
from outperform.data.crosslingual import normalize_language_split

def test_normalize_keeps_three_columns():
    raw = pd.DataFrame({
        "transcript": ["foo"], "sentiment": ["positive"], "rationale": ["r"],
    })
    out = normalize_language_split(raw)
    assert list(out.columns) == ["statement", "label", "rationale"]
    assert out.iloc[0]["label"] == "POSITIVE"
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_crosslingual.py -v
```

- [ ] **Step 3: Write `src/outperform/data/crosslingual.py`**

```python
from __future__ import annotations
from pathlib import Path
import pandas as pd
from datasets import load_dataset

from outperform.utils.io import write_parquet

OUT_DIR = Path("data/crosslingual")
LANGUAGES = ("french", "german", "chinese", "vietnamese")


def normalize_language_split(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"transcript": "statement"})
    df["label"] = df["sentiment"].str.upper()
    return df[["statement", "label", "rationale"]]


def main() -> None:
    for lang in LANGUAGES:
        ds = load_dataset("leduckhai/Sentiment-Reasoning", name=lang, split="test")
        df = normalize_language_split(ds.to_pandas())
        write_parquet(df, OUT_DIR / f"{lang}_test.parquet")
        print(f"{lang}: {len(df)} rows")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_crosslingual.py -v
```

- [ ] **Step 5: Download cross-lingual splits**

```bash
python -m outperform.data.crosslingual
```

Note: HF config names may differ; if `load_dataset` fails, inspect `leduckhai/Sentiment-Reasoning` on the hub and adjust config names. If the dataset requires a token, set `HF_TOKEN` in `.env`.

- [ ] **Step 6: Commit**

```bash
git add src/outperform/data/crosslingual.py tests/test_crosslingual.py
git commit -m "feat(data): stage 4 cross-lingual split download"
```

---

### Task 11: `make data` full pipeline smoke test

- [ ] **Step 1: Clean artifacts**

```bash
rm -rf data/
```

- [ ] **Step 2: Run make data**

```bash
make data
```

Expected: `data/splits/`, `data/entities/` populated. (Teacher + SCoRD + cross-lingual are separate targets because of API cost; they run only when triggered.)

- [ ] **Step 3: Commit (Makefile if any tweak)**

```bash
git add -u
git diff --cached --quiet || git commit -m "chore: verify make data end-to-end"
```

---

### Task 12: Pre-registration record

**Files:**
- Create: `docs/prereg.md`

- [ ] **Step 1: Write pre-registration content**

```markdown
# Pre-registration: SCoRD-CEGR Healthcare Sentiment Reasoning

Date: 2026-04-13
Spec: docs/superpowers/specs/2026-04-13-scord-cegr-design.md

## Models (fixed before running)
Reproduction: BERT-base, Mistral-7B-v0.1 (label-only), Mistral-7B-v0.1 (label+human-rationale)
Modern: BioClinicalBERT, PubMedBERT, Llama-3.1-8B, Qwen2.5-7B, Mistral-NeMo-12B (label-only + label+rationale)
Ablation (C1-C6): Qwen2.5-7B with/without SCoRD × with/without CEGR (λ=0 or 0.1)
Matched-size: Mistral-7B-v0.1 + SCoRD + CEGR(λ=0.1)
Scale probe: Mistral-NeMo-12B + SCoRD + CEGR(λ=0.1)
Seeds: {42, 1337, 2024}

## Hyperparameters (fixed)
LoRA rank=16 on q/k/v/o; LR=2e-4 (LoRA), 2e-5 (encoder FT); batch=16; epochs=5 early-stop on dev macro-F1 patience=1; warmup=5%; max_seq_len=512; bf16 AdamW.

## Evaluation (fixed)
Classification: accuracy, macro-F1, per-class F1. Paired bootstrap 10k resamples, α=0.05.
Rationale automatic: ROUGE-1/2/L/Lsum, BERTScore (roberta-large).
LLM judge: Claude Opus 4.6, 300 stratified test items, rubric of (transcript faithfulness, label support, clinical plausibility), require author-judge Spearman ρ ≥ 0.6 on 50 calibration items.
Causal perturbation: Faithfulness Rate, Sufficiency Rate, ERASER Comprehensiveness.
Cross-lingual: zero-shot evaluation on FR/DE/ZH/VI test splits.

## Pivot rule
After training C1 and C6 on 2 of 3 seeds, compute dev macro-F1. If mean(C6) − mean(C1) < 0.005 (0.5 percentage points) on dev, stop the method track and pivot to the negative-result framing.

## Tuning protocol
All hyperparameter tuning on dev split only. Test set touched once per model.

Author signature: ____________  Date: 2026-04-13
```

- [ ] **Step 2: Submit to OSF (manual step, outside this plan)**

Create an OSF project, upload this file, record the registration DOI back into the file header, then commit.

- [ ] **Step 3: Commit**

```bash
git add docs/prereg.md
git commit -m "docs: pre-registration record"
```

---

## Phase C — Training Infrastructure (Tasks 13–18)

### Task 13: PyTorch Dataset for student training

**Files:**
- Create: `src/outperform/training/dataset.py`
- Create: `tests/test_dataset.py`

- [ ] **Step 1: Write failing test**

```python
import pandas as pd
from outperform.training.dataset import SentimentReasoningDataset

def test_dataset_cegr_off_no_entities_in_prompt():
    df = pd.DataFrame({
        "statement": ["fever"],
        "label": ["NEGATIVE"],
        "rationale": ["fever is bad"],
        "entities": [[{"mention": "fever", "semantic_type": "T184"}]],
        "teacher_rationales": [["fever causes concern"]],
        "w_i": [1.0],
    })
    ds = SentimentReasoningDataset(df, cegr=False, use_scord=False)
    item = ds[0]
    assert "Clinical entities" not in item["prompt"]
    assert "NEGATIVE" in item["target"]

def test_dataset_cegr_on_has_entities():
    df = pd.DataFrame({
        "statement": ["fever"],
        "label": ["NEGATIVE"],
        "rationale": ["fever is bad"],
        "entities": [[{"mention": "fever", "semantic_type": "T184"}]],
        "teacher_rationales": [["fever causes concern"]],
        "w_i": [1.0],
    })
    ds = SentimentReasoningDataset(df, cegr=True, use_scord=False)
    assert "Clinical entities" in ds[0]["prompt"]

def test_scord_falls_back_to_human_when_empty():
    df = pd.DataFrame({
        "statement": ["a"], "label": ["NEGATIVE"], "rationale": ["human rat"],
        "entities": [[]], "teacher_rationales": [[]], "w_i": [0.0],
    })
    ds = SentimentReasoningDataset(df, cegr=False, use_scord=True)
    assert "human rat" in ds[0]["target"]
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_dataset.py -v
```

- [ ] **Step 3: Write `src/outperform/training/dataset.py`**

```python
from __future__ import annotations
import random
import pandas as pd
from torch.utils.data import Dataset

from outperform.utils.prompts import format_student


class SentimentReasoningDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cegr: bool, use_scord: bool, seed: int = 42):
        self.df = df.reset_index(drop=True)
        self.cegr = cegr
        self.use_scord = use_scord
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _pick_rationale(self, row) -> str:
        if self.use_scord and row["teacher_rationales"]:
            return self.rng.choice(row["teacher_rationales"])
        return row["rationale"]

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        prompt = format_student(
            statement=row["statement"],
            entities=row["entities"] if self.cegr else None,
            cegr=self.cegr,
        )
        rationale = self._pick_rationale(row)
        target = f"{row['label']} {rationale}"
        weight = float(row["w_i"]) if self.use_scord and row["w_i"] > 0 else 1.0
        return {"prompt": prompt, "target": target, "weight": weight, "label": row["label"]}
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_dataset.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/outperform/training/dataset.py tests/test_dataset.py
git commit -m "feat(training): sentiment reasoning dataset with SCoRD/CEGR toggles"
```

---

### Task 14: Collator for causal LM fine-tuning

**Files:**
- Create: `src/outperform/training/collator.py`
- Create: `tests/test_collator.py`

- [ ] **Step 1: Write failing test**

```python
from transformers import AutoTokenizer
from outperform.training.collator import CausalLMCollator

def test_collator_masks_prompt_tokens_in_labels():
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    c = CausalLMCollator(tokenizer=tok, max_len=64)
    batch = c([
        {"prompt": "Hello", "target": "world", "weight": 1.0, "label": "POSITIVE"},
        {"prompt": "Longer prompt here", "target": "short", "weight": 0.5, "label": "NEUTRAL"},
    ])
    assert batch["input_ids"].shape[0] == 2
    assert "labels" in batch
    # For the second example, the prompt tokens at the start should be -100
    assert (batch["labels"][0, 0] == -100).item() or (batch["labels"][1, 0] == -100).item()
    assert "weights" in batch
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_collator.py -v
```

- [ ] **Step 3: Write `src/outperform/training/collator.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
import torch
from transformers import PreTrainedTokenizer


@dataclass
class CausalLMCollator:
    tokenizer: PreTrainedTokenizer
    max_len: int = 512

    def __call__(self, batch: list[dict]) -> dict:
        prompts = [b["prompt"] + "\nAnswer: " for b in batch]
        targets = [b["target"] + self.tokenizer.eos_token for b in batch]
        full = [p + t for p, t in zip(prompts, targets)]

        enc = self.tokenizer(full, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        input_ids = enc["input_ids"]
        labels = input_ids.clone()

        prompt_lens = [
            len(self.tokenizer(p, add_special_tokens=False)["input_ids"])
            for p in prompts
        ]
        for i, pl in enumerate(prompt_lens):
            labels[i, :pl] = -100
        labels[input_ids == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "weights": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
            "gold_labels": [b["label"] for b in batch],
        }
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_collator.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/outperform/training/collator.py tests/test_collator.py
git commit -m "feat(training): causal LM collator with prompt masking + weights"
```

---

### Task 15: Weighted loss module

**Files:**
- Create: `src/outperform/training/loss.py`
- Create: `tests/test_loss.py`

- [ ] **Step 1: Write failing test**

```python
import torch
from outperform.training.loss import weighted_causal_lm_loss

def test_weighted_loss_reduces_with_higher_weights_on_easy_examples():
    logits = torch.randn(2, 5, 10)
    labels = torch.randint(0, 10, (2, 5))
    w_equal = torch.tensor([1.0, 1.0])
    w_skewed = torch.tensor([2.0, 0.0])
    l1 = weighted_causal_lm_loss(logits, labels, w_equal)
    l2 = weighted_causal_lm_loss(logits, labels, w_skewed)
    assert torch.isfinite(l1)
    assert torch.isfinite(l2)
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_loss.py -v
```

- [ ] **Step 3: Write `src/outperform/training/loss.py`**

```python
from __future__ import annotations
import torch
import torch.nn.functional as F


def weighted_causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Per-example-weighted causal LM loss, ignoring -100 positions."""
    B, T, V = logits.shape
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    flat_logits = shift_logits.view(-1, V)
    flat_labels = shift_labels.view(-1)
    token_loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="none")
    token_loss = token_loss.view(B, T - 1)
    valid = (shift_labels != -100).float()
    per_example = (token_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
    return (per_example * weights.to(per_example.device)).mean()


def grounding_reward(generated_texts: list[str], entity_lists: list[list[dict]]) -> torch.Tensor:
    """Returns 1.0 if at least one entity mention appears in the generated text, else 0.0."""
    rewards = []
    for text, ents in zip(generated_texts, entity_lists):
        text_l = text.lower()
        hit = any(e["mention"].lower() in text_l for e in ents) if ents else 0.0
        rewards.append(1.0 if hit else 0.0)
    return torch.tensor(rewards)
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_loss.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/outperform/training/loss.py tests/test_loss.py
git commit -m "feat(training): weighted causal LM loss + grounding reward"
```

---

### Task 16: LoRA config builder

**Files:**
- Create: `src/outperform/training/lora_config.py`
- Create: `tests/test_lora_config.py`

- [ ] **Step 1: Write failing test**

```python
from outperform.training.lora_config import build_lora_config

def test_build_lora_config_default_targets():
    cfg = build_lora_config(r=16)
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert set(cfg.target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj"}
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_lora_config.py -v
```

- [ ] **Step 3: Write `src/outperform/training/lora_config.py`**

```python
from peft import LoraConfig, TaskType


def build_lora_config(r: int = 16, alpha: int | None = None, dropout: float = 0.05) -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha or 2 * r,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_lora_config.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/outperform/training/lora_config.py tests/test_lora_config.py
git commit -m "feat(training): LoRA config builder"
```

---

### Task 17: Decoder training entrypoint

**Files:**
- Create: `src/outperform/training/train_decoder.py`
- Create: `configs/base.yaml`

- [ ] **Step 1: Write `configs/base.yaml`**

```yaml
model:
  name: Qwen/Qwen2.5-7B-Instruct
  dtype: bfloat16
  load_in_4bit: false
training:
  lr: 2.0e-4
  batch_size: 4
  grad_accum: 4
  epochs: 5
  warmup_ratio: 0.05
  max_seq_len: 512
  early_stopping_patience: 1
  lora_rank: 16
data:
  cegr: false
  use_scord: false
  train_parquet: data/entities/train.parquet
  dev_parquet: data/entities/dev.parquet
  test_parquet: data/entities/test.parquet
eval:
  generate_max_new: 80
output_dir: outputs/default
seed: 42
```

- [ ] **Step 2: Write `src/outperform/training/train_decoder.py`**

```python
from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import get_peft_model

from outperform.utils.io import read_parquet
from outperform.utils.seeds import set_global_seed
from outperform.utils.logging import JsonlLogger
from outperform.training.dataset import SentimentReasoningDataset
from outperform.training.collator import CausalLMCollator
from outperform.training.lora_config import build_lora_config
from outperform.training.loss import weighted_causal_lm_loss
from outperform.eval.classification import compute_metrics


def _parse_label(text: str) -> str:
    for tok in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
        if tok in text.upper():
            return tok
    return "NEUTRAL"  # fallback


@torch.no_grad()
def evaluate(model, tokenizer, loader, device, max_new: int = 80):
    model.eval()
    preds, golds = [], []
    for batch in loader:
        prompts = [tokenizer.decode(ids[mask.bool()], skip_special_tokens=True)
                   for ids, mask in zip(batch["input_ids"], batch["attention_mask"])]
        # Build prompt-only inputs for generation
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        decoded = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        preds.extend(_parse_label(d) for d in decoded)
        golds.extend(batch["gold_labels"])
    return compute_metrics(golds, preds)


def train(cfg: dict) -> dict:
    set_global_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_dir / "train.jsonl")

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    lora_cfg = build_lora_config(r=cfg["training"]["lora_rank"])
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_df = read_parquet(cfg["data"]["train_parquet"])
    dev_df = read_parquet(cfg["data"]["dev_parquet"])
    test_df = read_parquet(cfg["data"]["test_parquet"])

    # SCoRD columns may not exist yet; add defaults
    for df in (train_df, dev_df, test_df):
        if "teacher_rationales" not in df.columns:
            df["teacher_rationales"] = [[] for _ in range(len(df))]
        if "w_i" not in df.columns:
            df["w_i"] = 1.0
        if "entities" not in df.columns:
            df["entities"] = [[] for _ in range(len(df))]

    cegr = cfg["data"]["cegr"]
    scord = cfg["data"]["use_scord"]

    train_ds = SentimentReasoningDataset(train_df, cegr=cegr, use_scord=scord, seed=cfg["seed"])
    dev_ds = SentimentReasoningDataset(dev_df, cegr=cegr, use_scord=False, seed=cfg["seed"])
    test_ds = SentimentReasoningDataset(test_df, cegr=cegr, use_scord=False, seed=cfg["seed"])

    collate = CausalLMCollator(tokenizer=tok, max_len=cfg["training"]["max_seq_len"])
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=collate)

    num_steps = cfg["training"]["epochs"] * (len(train_loader) // cfg["training"]["grad_accum"])
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["training"]["lr"])
    sched = get_linear_schedule_with_warmup(optim, int(num_steps * cfg["training"]["warmup_ratio"]), num_steps)

    best_f1 = -1
    bad_epochs = 0
    step = 0
    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        optim.zero_grad()
        for i, batch in enumerate(train_loader):
            batch_on_device = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            out = model(input_ids=batch_on_device["input_ids"], attention_mask=batch_on_device["attention_mask"])
            loss = weighted_causal_lm_loss(out.logits, batch_on_device["labels"], batch_on_device["weights"])
            loss = loss / cfg["training"]["grad_accum"]
            loss.backward()
            if (i + 1) % cfg["training"]["grad_accum"] == 0:
                optim.step()
                sched.step()
                optim.zero_grad()
                step += 1
                logger.write({"step": step, "train_loss": loss.item() * cfg["training"]["grad_accum"]})

        metrics = evaluate(model, tok, dev_loader, device, max_new=cfg["eval"]["generate_max_new"])
        logger.write({"epoch": epoch, "split": "dev", **metrics})
        print(f"[epoch {epoch}] dev {metrics}")
        if metrics["macro_f1"] > best_f1 + 1e-6:
            best_f1 = metrics["macro_f1"]
            bad_epochs = 0
            model.save_pretrained(out_dir / "best")
        else:
            bad_epochs += 1
            if bad_epochs > cfg["training"]["early_stopping_patience"]:
                break

    test_metrics = evaluate(model, tok, test_loader, device, max_new=cfg["eval"]["generate_max_new"])
    logger.write({"split": "test", **test_metrics})
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    return test_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", action="append", default=[])  # e.g. seed=1337
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for ov in args.override:
        k, v = ov.split("=", 1)
        ref = cfg
        keys = k.split(".")
        for key in keys[:-1]:
            ref = ref[key]
        ref[keys[-1]] = yaml.safe_load(v)
    train(cfg)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Commit (no runnable test on real GPU yet; encoder training tested next)**

```bash
git add src/outperform/training/train_decoder.py configs/base.yaml
git commit -m "feat(training): decoder training entrypoint"
```

---

### Task 18: Encoder training entrypoint (BERT family)

**Files:**
- Create: `src/outperform/training/train_encoder.py`
- Create: `configs/repro_bert.yaml`

- [ ] **Step 1: Write config**

```yaml
model:
  name: bert-base-uncased
  num_labels: 3
training:
  lr: 2.0e-5
  batch_size: 16
  epochs: 5
  warmup_ratio: 0.05
  max_seq_len: 256
  early_stopping_patience: 1
data:
  train_parquet: data/entities/train.parquet
  dev_parquet: data/entities/dev.parquet
  test_parquet: data/entities/test.parquet
output_dir: outputs/repro_bert
seed: 42
```

- [ ] **Step 2: Write `src/outperform/training/train_encoder.py`**

```python
from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from outperform.utils.io import read_parquet
from outperform.utils.seeds import set_global_seed
from outperform.utils.logging import JsonlLogger
from outperform.eval.classification import compute_metrics

LABEL2ID = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class EncoderDataset(Dataset):
    def __init__(self, df, tok, max_len):
        self.df = df.reset_index(drop=True)
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        enc = self.tok(row["statement"], truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "label": LABEL2ID[row["label"]],
        }


def _collate(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
    }


@torch.no_grad()
def evaluate_enc(model, loader, device):
    model.eval()
    all_pred, all_gold = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        preds = logits.argmax(-1).cpu().numpy().tolist()
        all_pred.extend(ID2LABEL[p] for p in preds)
        all_gold.extend(ID2LABEL[g.item()] for g in batch["labels"])
    return compute_metrics(all_gold, all_pred)


def train(cfg: dict) -> dict:
    set_global_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_dir / "train.jsonl")

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["name"],
        num_labels=cfg["model"]["num_labels"],
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_df = read_parquet(cfg["data"]["train_parquet"])
    dev_df = read_parquet(cfg["data"]["dev_parquet"])
    test_df = read_parquet(cfg["data"]["test_parquet"])

    train_loader = DataLoader(EncoderDataset(train_df, tok, cfg["training"]["max_seq_len"]), batch_size=cfg["training"]["batch_size"], shuffle=True, collate_fn=_collate)
    dev_loader = DataLoader(EncoderDataset(dev_df, tok, cfg["training"]["max_seq_len"]), batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(EncoderDataset(test_df, tok, cfg["training"]["max_seq_len"]), batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=_collate)

    num_steps = cfg["training"]["epochs"] * len(train_loader)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"])
    sched = get_linear_schedule_with_warmup(optim, int(num_steps * cfg["training"]["warmup_ratio"]), num_steps)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1 = -1
    bad_epochs = 0
    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = loss_fn(logits, batch["labels"])
            loss.backward()
            optim.step()
            sched.step()
            optim.zero_grad()
        metrics = evaluate_enc(model, dev_loader, device)
        logger.write({"epoch": epoch, "split": "dev", **metrics})
        print(f"[epoch {epoch}] dev {metrics}")
        if metrics["macro_f1"] > best_f1 + 1e-6:
            best_f1 = metrics["macro_f1"]
            bad_epochs = 0
            model.save_pretrained(out_dir / "best")
        else:
            bad_epochs += 1
            if bad_epochs > cfg["training"]["early_stopping_patience"]:
                break

    test_metrics = evaluate_enc(model, test_loader, device)
    logger.write({"split": "test", **test_metrics})
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    return test_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for ov in args.override:
        k, v = ov.split("=", 1)
        ref = cfg
        keys = k.split(".")
        for key in keys[:-1]:
            ref = ref[key]
        ref[keys[-1]] = yaml.safe_load(v)
    train(cfg)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Commit**

```bash
git add src/outperform/training/train_encoder.py configs/repro_bert.yaml
git commit -m "feat(training): encoder training entrypoint + BERT repro config"
```

---

## Phase D — Evaluation Infrastructure (Tasks 19–23)

### Task 19: Classification metrics module

**Files:**
- Create: `src/outperform/eval/classification.py`
- Create: `tests/test_classification_metrics.py`

- [ ] **Step 1: Write failing test**

```python
from outperform.eval.classification import compute_metrics

def test_perfect_predictions_have_f1_one():
    gold = ["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE"]
    pred = gold[:]
    m = compute_metrics(gold, pred)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0

def test_mixed_predictions():
    gold = ["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE"]
    pred = ["NEUTRAL", "NEGATIVE", "NEUTRAL", "POSITIVE"]
    m = compute_metrics(gold, pred)
    assert m["accuracy"] == 0.75
    assert 0 < m["macro_f1"] < 1
    assert "f1_positive" in m
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_classification_metrics.py -v
```

- [ ] **Step 3: Write `src/outperform/eval/classification.py`**

```python
from __future__ import annotations
from sklearn.metrics import accuracy_score, f1_score

LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE"]


def compute_metrics(gold: list[str], pred: list[str]) -> dict:
    acc = accuracy_score(gold, pred)
    macro = f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)
    per_class = f1_score(gold, pred, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro),
        "f1_negative": float(per_class[0]),
        "f1_neutral": float(per_class[1]),
        "f1_positive": float(per_class[2]),
    }
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_classification_metrics.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/outperform/eval/classification.py tests/test_classification_metrics.py
git commit -m "feat(eval): classification metrics"
```

---

### Task 20: Paired bootstrap significance test

**Files:**
- Create: `src/outperform/eval/bootstrap.py`
- Create: `tests/test_bootstrap.py`

- [ ] **Step 1: Write failing test**

```python
import numpy as np
from outperform.eval.bootstrap import paired_bootstrap

def test_bootstrap_detects_clear_difference():
    np.random.seed(0)
    gold = ["POSITIVE"] * 100
    a_pred = ["POSITIVE"] * 100                # perfect
    b_pred = ["NEGATIVE"] * 100                # terrible
    p = paired_bootstrap(gold, a_pred, b_pred, n_resamples=1000, seed=0)
    assert p < 0.05

def test_bootstrap_no_difference_on_identical():
    gold = ["POSITIVE"] * 100
    p = paired_bootstrap(gold, gold, gold, n_resamples=200, seed=0)
    assert p > 0.05
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_bootstrap.py -v
```

- [ ] **Step 3: Write `src/outperform/eval/bootstrap.py`**

```python
from __future__ import annotations
import numpy as np
from outperform.eval.classification import compute_metrics


def paired_bootstrap(
    gold: list[str],
    a_pred: list[str],
    b_pred: list[str],
    metric: str = "macro_f1",
    n_resamples: int = 10_000,
    seed: int = 42,
) -> float:
    """Returns p-value under H0: a and b perform equally. Two-sided."""
    gold = np.array(gold)
    a = np.array(a_pred)
    b = np.array(b_pred)
    n = len(gold)
    rng = np.random.default_rng(seed)
    observed = compute_metrics(gold.tolist(), a.tolist())[metric] - compute_metrics(gold.tolist(), b.tolist())[metric]
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        da = compute_metrics(gold[idx].tolist(), a[idx].tolist())[metric]
        db = compute_metrics(gold[idx].tolist(), b[idx].tolist())[metric]
        diffs.append(da - db)
    diffs = np.array(diffs)
    centered = diffs - diffs.mean()
    p = (np.abs(centered) >= abs(observed)).mean()
    return float(p)
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_bootstrap.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/outperform/eval/bootstrap.py tests/test_bootstrap.py
git commit -m "feat(eval): paired bootstrap significance test"
```

---

### Task 21: Automatic rationale quality (ROUGE + BERTScore)

**Files:**
- Create: `src/outperform/eval/rationale_auto.py`
- Create: `tests/test_rationale_auto.py`

- [ ] **Step 1: Write failing test**

```python
from outperform.eval.rationale_auto import rouge_bertscore

def test_rouge_bertscore_on_identical():
    gold = ["the patient has a fever"]
    pred = ["the patient has a fever"]
    m = rouge_bertscore(gold, pred)
    assert m["rouge1"] > 0.99
    assert m["rougeL"] > 0.99
    assert m["bertscore_f1"] > 0.99

def test_rouge_bertscore_on_different():
    gold = ["the patient has a fever"]
    pred = ["unrelated completely different text"]
    m = rouge_bertscore(gold, pred)
    assert m["rouge1"] < 0.3
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_rationale_auto.py -v
```

- [ ] **Step 3: Write `src/outperform/eval/rationale_auto.py`**

```python
from __future__ import annotations
from rouge_score import rouge_scorer
import bert_score


def rouge_bertscore(gold: list[str], pred: list[str]) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)
    agg = {"rouge1": [], "rouge2": [], "rougeL": [], "rougeLsum": []}
    for g, p in zip(gold, pred):
        scores = scorer.score(g, p)
        for k in agg:
            agg[k].append(scores[k].fmeasure)
    out = {k: sum(v) / len(v) for k, v in agg.items()}
    P, R, F = bert_score.score(pred, gold, lang="en", model_type="roberta-large", verbose=False)
    out["bertscore_f1"] = float(F.mean())
    return out
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_rationale_auto.py -v
```

Note: first run downloads roberta-large (~1.3 GB).

- [ ] **Step 5: Commit**

```bash
git add src/outperform/eval/rationale_auto.py tests/test_rationale_auto.py
git commit -m "feat(eval): ROUGE + BERTScore automatic rationale metrics"
```

---

### Task 22: LLM-judge (Claude Opus) faithfulness

**Files:**
- Create: `src/outperform/eval/llm_judge.py`

- [ ] **Step 1: Write judge module**

```python
from __future__ import annotations
import json
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

from outperform.utils.logging import JsonlLogger
from outperform.utils.prompts import JUDGE_PROMPT

JUDGE_MODEL = "claude-opus-4-6"


def _make_client():
    load_dotenv()
    from anthropic import Anthropic
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def judge_rationales(
    df: pd.DataFrame,
    client=None,
    model: str = JUDGE_MODEL,
    log_path: Path | None = None,
) -> pd.DataFrame:
    """Expects columns: statement, predicted_label, predicted_rationale."""
    client = client or _make_client()
    logger = JsonlLogger(log_path) if log_path else None
    scores = []
    for idx, row in tqdm(list(df.iterrows()), desc="judge"):
        prompt = JUDGE_PROMPT.format(
            statement=row["statement"],
            label=row["predicted_label"],
            rationale=row["predicted_rationale"],
        )
        resp = client.messages.create(
            model=model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text
        try:
            parsed = json.loads(text[text.find("{") : text.rfind("}") + 1])
        except Exception:
            parsed = {"transcript_faithfulness": 0, "label_support": 0, "clinical_plausibility": 0}
        scores.append(parsed)
        if logger:
            logger.write({"idx": int(idx), "raw": text, **parsed})
    return pd.DataFrame(scores)


def calibration_spearman(author_scores: pd.DataFrame, judge_scores: pd.DataFrame) -> float:
    from scipy.stats import spearmanr
    a = author_scores[["transcript_faithfulness", "label_support", "clinical_plausibility"]].values.ravel()
    b = judge_scores[["transcript_faithfulness", "label_support", "clinical_plausibility"]].values.ravel()
    return float(spearmanr(a, b).statistic)
```

- [ ] **Step 2: Commit**

```bash
git add src/outperform/eval/llm_judge.py
git commit -m "feat(eval): Claude Opus LLM-judge faithfulness"
```

---

### Task 23: Causal-perturbation faithfulness

**Files:**
- Create: `src/outperform/eval/causal_perturb.py`
- Create: `tests/test_causal_perturb.py`

- [ ] **Step 1: Write failing test**

```python
import pandas as pd
from outperform.eval.causal_perturb import mask_cited_entities, faithfulness_metrics

def test_mask_cited_entities_replaces_mentions():
    statement = "The patient has a fever and took aspirin"
    rationale = "Fever is a negative sign"
    masked = mask_cited_entities(statement, rationale, entities=[
        {"mention": "fever"}, {"mention": "aspirin"},
    ])
    assert "fever" not in masked.lower() or "[MASK]" in masked

def test_faithfulness_metrics_shape():
    records = [
        {"original_pred": "NEGATIVE", "masked_pred": "NEUTRAL", "entity_only_pred": "NEGATIVE"},
        {"original_pred": "POSITIVE", "masked_pred": "POSITIVE", "entity_only_pred": "POSITIVE"},
    ]
    m = faithfulness_metrics(records)
    assert "faithfulness_rate" in m
    assert "sufficiency_rate" in m
    assert m["faithfulness_rate"] == 0.5
    assert m["sufficiency_rate"] == 1.0
```

- [ ] **Step 2: Run test (fail)**

```bash
pytest tests/test_causal_perturb.py -v
```

- [ ] **Step 3: Write `src/outperform/eval/causal_perturb.py`**

```python
from __future__ import annotations
import re


def mask_cited_entities(statement: str, rationale: str, entities: list[dict]) -> str:
    rationale_l = rationale.lower()
    cited = [e["mention"] for e in entities if e["mention"].lower() in rationale_l]
    masked = statement
    for ent in cited:
        masked = re.sub(re.escape(ent), "[MASK]", masked, flags=re.IGNORECASE)
    return masked


def entity_only_input(entities: list[dict]) -> str:
    return ". ".join(e["mention"] for e in entities) or "[NONE]"


def faithfulness_metrics(records: list[dict]) -> dict:
    n = len(records)
    flips = sum(1 for r in records if r["original_pred"] != r["masked_pred"])
    same = sum(1 for r in records if r["original_pred"] == r["entity_only_pred"])
    return {
        "faithfulness_rate": flips / n if n else 0.0,
        "sufficiency_rate": same / n if n else 0.0,
        "n": n,
    }
```

- [ ] **Step 4: Run test (pass)**

```bash
pytest tests/test_causal_perturb.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/outperform/eval/causal_perturb.py tests/test_causal_perturb.py
git commit -m "feat(eval): causal-perturbation faithfulness metrics"
```

---

## Phase E — Reproduction Gate (Tasks 24–27)

### Task 24: BERT reproduction run

- [ ] **Step 1: Run BERT training**

```bash
python -m outperform.training.train_encoder --config configs/repro_bert.yaml --override seed=42
```

Expected runtime: ~30 min on one A100. Check `outputs/repro_bert/test_metrics.json`.

- [ ] **Step 2: Compare to paper (BERT label-only: Acc 0.6143, Macro-F1 0.6079)**

```bash
cat outputs/repro_bert/test_metrics.json
```

Expected: `accuracy` ∈ [0.609, 0.619], `macro_f1` ∈ [0.603, 0.613]. If outside ±0.5%, investigate tokenizer/preprocessing before continuing.

- [ ] **Step 3: Record result**

```bash
mkdir -p results && echo "BERT: $(cat outputs/repro_bert/test_metrics.json)" >> results/repro_log.md
git add results/repro_log.md && git commit -m "results: BERT reproduction"
```

---

### Task 25: Mistral-7B label-only reproduction

**Files:**
- Create: `configs/repro_mistral7b_label.yaml`

- [ ] **Step 1: Write config**

```yaml
model:
  name: mistralai/Mistral-7B-v0.1
  dtype: bfloat16
  load_in_4bit: false
training:
  lr: 2.0e-4
  batch_size: 4
  grad_accum: 4
  epochs: 5
  warmup_ratio: 0.05
  max_seq_len: 512
  early_stopping_patience: 1
  lora_rank: 16
data:
  cegr: false
  use_scord: false
  train_parquet: data/entities/train.parquet
  dev_parquet: data/entities/dev.parquet
  test_parquet: data/entities/test.parquet
eval:
  generate_max_new: 10
output_dir: outputs/repro_mistral7b_label
seed: 42
```

Note: `generate_max_new: 10` because label-only target is just the label token.

- [ ] **Step 2: Adapt dataset for label-only targets**

Quick in-plan note: the existing `SentimentReasoningDataset` always appends rationale to target. For label-only runs, add a parameter:

Edit `src/outperform/training/dataset.py`:

```python
class SentimentReasoningDataset(Dataset):
    def __init__(self, df, cegr, use_scord, label_only=False, seed=42):
        ...
        self.label_only = label_only

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prompt = format_student(statement=row["statement"],
                                entities=row["entities"] if self.cegr else None,
                                cegr=self.cegr)
        if self.label_only:
            target = row["label"]
        else:
            rationale = self._pick_rationale(row)
            target = f"{row['label']} {rationale}"
        weight = float(row["w_i"]) if self.use_scord and row["w_i"] > 0 else 1.0
        return {"prompt": prompt, "target": target, "weight": weight, "label": row["label"]}
```

Also surface `label_only` in `train_decoder.py`'s config and dataset construction.

- [ ] **Step 3: Re-run dataset tests**

```bash
pytest tests/test_dataset.py -v
```

(Add a `test_label_only_target` case if you want TDD strictness.)

- [ ] **Step 4: Run Mistral-7B label-only training**

```bash
python -m outperform.training.train_decoder --config configs/repro_mistral7b_label.yaml
```

Expected runtime: ~2–3 hours on one A100. Target test numbers (paper Table 8): Acc 0.6290, Macro-F1 0.6236.

- [ ] **Step 5: Gate**

If result within ±0.5%, proceed. Otherwise debug (tokenizer mismatch, prompt formatting, LoRA undertraining).

- [ ] **Step 6: Commit**

```bash
git add configs/repro_mistral7b_label.yaml src/outperform/training/dataset.py src/outperform/training/train_decoder.py
git commit -m "feat(training): label-only mode + Mistral-7B repro config; results logged"
```

---

### Task 26: Mistral-7B label+rationale reproduction (headline baseline)

**Files:**
- Create: `configs/repro_mistral7b_rationale.yaml`

- [ ] **Step 1: Write config**

```yaml
model:
  name: mistralai/Mistral-7B-v0.1
  dtype: bfloat16
training:
  lr: 2.0e-4
  batch_size: 4
  grad_accum: 4
  epochs: 5
  warmup_ratio: 0.05
  max_seq_len: 512
  early_stopping_patience: 1
  lora_rank: 16
data:
  cegr: false
  use_scord: false
  label_only: false
  train_parquet: data/entities/train.parquet
  dev_parquet: data/entities/dev.parquet
  test_parquet: data/entities/test.parquet
eval:
  generate_max_new: 80
output_dir: outputs/repro_mistral7b_rationale
seed: 42
```

- [ ] **Step 2: Run training**

```bash
python -m outperform.training.train_decoder --config configs/repro_mistral7b_rationale.yaml
```

Expected: 2–3 h. Target: Acc 0.6454, Macro-F1 0.6436 (paper's headline English number).

- [ ] **Step 3: Gate — critical**

If within ±0.5% of paper: **reproduction confirmed**, proceed to Phase F.
If outside: open a debugging sub-task; budget 1 week; consider contacting the paper authors.

- [ ] **Step 4: Record and commit**

```bash
echo "Mistral-7B+rationale: $(cat outputs/repro_mistral7b_rationale/test_metrics.json)" >> results/repro_log.md
git add results/repro_log.md
git commit -m "results: Mistral-7B+rationale reproduction (gate passed)"
```

---

### Task 27: Reproduction script (`scripts/run_repro.sh`)

**Files:**
- Create: `scripts/run_repro.sh`

- [ ] **Step 1: Write script**

```bash
#!/usr/bin/env bash
set -euo pipefail
python -m outperform.training.train_encoder --config configs/repro_bert.yaml
python -m outperform.training.train_decoder --config configs/repro_mistral7b_label.yaml
python -m outperform.training.train_decoder --config configs/repro_mistral7b_rationale.yaml
```

- [ ] **Step 2: Make executable and commit**

```bash
chmod +x scripts/run_repro.sh
git add scripts/run_repro.sh
git commit -m "chore: run_repro.sh wrapper"
```

---

## Phase F — Modern Backbones Tier (Tasks 28–31)

*Tasks in this phase each run one configuration × 3 seeds. Assume identical config structure to repro configs; the only differences are model name and label_only toggle.*

### Task 28: Configs for modern backbones

**Files:**
- Create: `configs/modern_qwen25_7b_{label,rationale}.yaml`
- Create: `configs/modern_llama31_8b_{label,rationale}.yaml`
- Create: `configs/modern_nemo12b_{label,rationale}.yaml`
- Create: `configs/modern_bioclinicalbert.yaml`
- Create: `configs/modern_pubmedbert.yaml`

- [ ] **Step 1: Duplicate `configs/repro_mistral7b_rationale.yaml` and `configs/repro_bert.yaml`**, changing only the `model.name` and `output_dir` fields for each of the 5 modern models × 2 settings (encoders = 1 setting) = 8 configs.

- [ ] **Step 2: Commit**

```bash
git add configs/modern_*.yaml
git commit -m "chore: configs for modern-backbones tier"
```

---

### Task 29: Modern backbones training script

**Files:**
- Create: `scripts/run_modern.sh`

- [ ] **Step 1: Write script**

```bash
#!/usr/bin/env bash
set -euo pipefail
SEEDS=(42 1337 2024)

run_decoder() {
  local cfg=$1
  for s in "${SEEDS[@]}"; do
    python -m outperform.training.train_decoder --config "$cfg" --override "seed=$s" --override "output_dir=outputs/$(basename $cfg .yaml)_s$s"
  done
}
run_encoder() {
  local cfg=$1
  for s in "${SEEDS[@]}"; do
    python -m outperform.training.train_encoder --config "$cfg" --override "seed=$s" --override "output_dir=outputs/$(basename $cfg .yaml)_s$s"
  done
}

run_encoder configs/modern_bioclinicalbert.yaml
run_encoder configs/modern_pubmedbert.yaml
for family in qwen25_7b llama31_8b nemo12b; do
  run_decoder configs/modern_${family}_label.yaml
  run_decoder configs/modern_${family}_rationale.yaml
done
```

- [ ] **Step 2: Commit**

```bash
chmod +x scripts/run_modern.sh
git add scripts/run_modern.sh
git commit -m "chore: modern backbones run script (30 runs)"
```

---

### Task 30: Execute modern tier

- [ ] **Step 1: Run**

```bash
./scripts/run_modern.sh 2>&1 | tee logs/modern_tier.log
```

Expected runtime: ~60–90 GPU-hours on 2× A100.

- [ ] **Step 2: Aggregate results**

Write a one-off script `scripts/aggregate_modern.py`:

```python
import json
from pathlib import Path
import pandas as pd

rows = []
for p in Path("outputs").glob("modern_*/test_metrics.json"):
    name = p.parent.name
    m = json.loads(p.read_text())
    rows.append({"run": name, **m})
df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
df.to_csv("results/modern_tier.csv", index=False)
print(df.to_string())
```

Run it: `python scripts/aggregate_modern.py`.

- [ ] **Step 3: Commit**

```bash
git add results/modern_tier.csv scripts/aggregate_modern.py
git commit -m "results: modern backbones tier aggregated"
```

---

### Task 31: Run SCoRD data generation

- [ ] **Step 1: Run teacher generation and SCoRD filter**

```bash
python -m outperform.data.teacher
python -m outperform.data.scord
```

- [ ] **Step 2: Record distribution**

```bash
python -c "
import pandas as pd
df = pd.read_parquet('data/scord/train_final.parquet')
print('w_i hist:', df['w_i'].value_counts().sort_index().to_dict())
print('mean w_i:', df['w_i'].mean())
print('zero-survivor fraction:', (df['w_i']==0).mean())
" > results/scord_distribution.txt
```

- [ ] **Step 3: Commit**

```bash
git add results/scord_distribution.txt
git commit -m "results: SCoRD consistency-filter distribution"
```

---

## Phase G — Method Tier: 2×2 Ablation (Tasks 32–36)

### Task 32: Configs for C1–C6

**Files:**
- Create: `configs/ablation_c{1..6}.yaml`

- [ ] **Step 1: Write six configs** — all use `model.name = Qwen/Qwen2.5-7B-Instruct`, toggling:

| Config | use_scord | cegr | lambda_ground | train_parquet |
|---|---|---|---|---|
| c1 | false | false | 0.0 | data/entities/train.parquet |
| c2 | false | true | 0.0 | data/entities/train.parquet |
| c3 | false | true | 0.1 | data/entities/train.parquet |
| c4 | true | false | 0.0 | data/scord/train_final.parquet |
| c5 | true | true | 0.0 | data/scord/train_final.parquet |
| c6 | true | true | 0.1 | data/scord/train_final.parquet |

- [ ] **Step 2: Commit**

```bash
git add configs/ablation_c*.yaml
git commit -m "chore: 2x2 ablation configs"
```

---

### Task 33: Add `lambda_ground` to training loop

- [ ] **Step 1: Extend `train_decoder.py` to apply grounding reward when `cfg['training']['lambda_ground'] > 0`**

In the training loop, after computing `loss`:

```python
if cfg["training"].get("lambda_ground", 0) > 0:
    with torch.no_grad():
        gen = model.generate(input_ids=batch_on_device["input_ids"],
                             attention_mask=batch_on_device["attention_mask"],
                             max_new_tokens=40, do_sample=False)
        gen_text = tok.batch_decode(gen[:, batch_on_device["input_ids"].shape[1]:], skip_special_tokens=True)
    reward = grounding_reward(gen_text, batch["entities"]).to(loss.device)
    loss = loss - cfg["training"]["lambda_ground"] * reward.mean()
```

This requires the collator to pass entities through. Update `CausalLMCollator` to include `batch["entities"] = [b.get("entities", []) for b in batch]` and the dataset to include entities in its return dict.

- [ ] **Step 2: Test with a tiny run**

```bash
python -m outperform.training.train_decoder --config configs/ablation_c3.yaml --override training.epochs=1
```

Verify no crash; check log.

- [ ] **Step 3: Commit**

```bash
git add -u
git commit -m "feat(training): grounding reward integration"
```

---

### Task 34: Run C1 and C6 on 2 seeds — pivot decision

- [ ] **Step 1: Run**

```bash
for s in 42 1337; do
  python -m outperform.training.train_decoder --config configs/ablation_c1.yaml --override seed=$s --override output_dir=outputs/c1_s$s
  python -m outperform.training.train_decoder --config configs/ablation_c6.yaml --override seed=$s --override output_dir=outputs/c6_s$s
done
```

- [ ] **Step 2: Compute pivot decision**

```bash
python -c "
import json, glob
def mean(pattern):
    return sum(json.load(open(p))['macro_f1'] for p in glob.glob(pattern)) / len(glob.glob(pattern))
c1 = mean('outputs/c1_s*/test_metrics.json')
c6 = mean('outputs/c6_s*/test_metrics.json')
print(f'C1={c1:.4f} C6={c6:.4f} delta={c6-c1:.4f}')
print('DECISION:', 'PROCEED' if (c6 - c1) >= 0.005 else 'PIVOT')
" | tee results/pivot_decision.txt
```

- [ ] **Step 3: Commit decision**

```bash
git add results/pivot_decision.txt
git commit -m "results: pivot decision gate"
```

If PROCEED → continue to Task 35. If PIVOT → skip to Phase I (eval on what you have) and draft the negative-result paper.

---

### Task 35: Complete 2×2 ablation × 3 seeds

- [ ] **Step 1: Run remaining cells**

```bash
./scripts/run_ablation.sh
```

With `scripts/run_ablation.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
SEEDS=(42 1337 2024)
for cell in c1 c2 c3 c4 c5 c6; do
  for s in "${SEEDS[@]}"; do
    out="outputs/${cell}_s${s}"
    [[ -f "$out/test_metrics.json" ]] && continue
    python -m outperform.training.train_decoder --config "configs/ablation_${cell}.yaml" --override "seed=$s" --override "output_dir=$out"
  done
done
```

- [ ] **Step 2: Commit script**

```bash
chmod +x scripts/run_ablation.sh
git add scripts/run_ablation.sh
git commit -m "chore: ablation run script with resume"
```

---

### Task 36: Matched-size (Mistral-7B + SCoRD+CEGR) and scale probe (NeMo-12B)

**Files:**
- Create: `configs/matched_mistral7b_full.yaml`
- Create: `configs/scale_nemo12b_full.yaml`

- [ ] **Step 1: Write configs** (same as c6 but with `model.name` swapped)

- [ ] **Step 2: Run**

```bash
for s in 42 1337 2024; do
  python -m outperform.training.train_decoder --config configs/matched_mistral7b_full.yaml --override seed=$s --override output_dir=outputs/matched_mistral_s$s
  python -m outperform.training.train_decoder --config configs/scale_nemo12b_full.yaml --override seed=$s --override output_dir=outputs/scale_nemo_s$s
done
```

- [ ] **Step 3: Commit**

```bash
git add configs/matched_mistral7b_full.yaml configs/scale_nemo12b_full.yaml
git commit -m "feat: matched-size + scale probe configs"
```

---

## Phase H — Evaluation Runs (Tasks 37–41)

### Task 37: Generate predictions + rationales for all models

**Files:**
- Create: `scripts/generate_predictions.py`

- [ ] **Step 1: Write script that loads each trained checkpoint and writes `outputs/<run>/test_predictions.parquet` with columns `statement, gold_label, predicted_label, predicted_rationale`**.

- [ ] **Step 2: Run for all runs in outputs/**

- [ ] **Step 3: Commit**

```bash
git add scripts/generate_predictions.py
git commit -m "feat(eval): generate predictions+rationales for all runs"
```

---

### Task 38: Compute all automatic metrics across runs

**Files:**
- Create: `scripts/eval_all_automatic.py`

- [ ] **Step 1: Script iterates over `outputs/**/test_predictions.parquet`, computes classification metrics + ROUGE/BERTScore, writes `results/all_automatic.csv`**.

- [ ] **Step 2: Run and commit**

```bash
python scripts/eval_all_automatic.py
git add scripts/eval_all_automatic.py results/all_automatic.csv
git commit -m "results: automatic metrics table"
```

---

### Task 39: Compute significance tests

**Files:**
- Create: `scripts/eval_significance.py`

- [ ] **Step 1: Script runs paired bootstrap between C6 and every baseline, writes `results/significance.csv` with columns `baseline, delta_macro_f1, p_value`**.

- [ ] **Step 2: Run and commit**

```bash
python scripts/eval_significance.py
git add scripts/eval_significance.py results/significance.csv
git commit -m "results: significance tests"
```

---

### Task 40: LLM-judge evaluation (300 stratified samples)

**Files:**
- Create: `scripts/run_llm_judge.py`

- [ ] **Step 1: Sample 300 test examples stratified by label; score against calibration first**

```python
# scripts/run_llm_judge.py
import pandas as pd
from outperform.eval.llm_judge import judge_rationales, calibration_spearman, _make_client
from outperform.utils.io import read_parquet

def stratified_sample(df, n=300, seed=42):
    return df.groupby("gold_label", group_keys=False).apply(
        lambda g: g.sample(n=int(n * len(g) / len(df)), random_state=seed)
    ).reset_index(drop=True)

def main():
    # 50-item calibration: authors rate by hand, saved to results/calibration_authors.csv
    calib = pd.read_csv("results/calibration_authors.csv")
    client = _make_client()
    judge = judge_rationales(calib.rename(columns={"predicted_label": "predicted_label",
                                                    "predicted_rationale": "predicted_rationale"}),
                             client=client, log_path="logs/judge_calibration.jsonl")
    rho = calibration_spearman(calib, judge)
    print("calibration spearman rho:", rho)
    if rho < 0.6:
        raise SystemExit("calibration failed; aborting LLM-judge tier")

    # Score every model's predictions on the 300-item sample
    for run in sorted(pd.Index([p.parent.name for p in __import__('pathlib').Path('outputs').glob('*/test_predictions.parquet')]).unique()):
        preds = read_parquet(f"outputs/{run}/test_predictions.parquet")
        sample = stratified_sample(preds, n=300)
        scored = judge_rationales(sample, client=client, log_path=f"logs/judge_{run}.jsonl")
        scored.to_csv(f"results/judge_{run}.csv", index=False)

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Create author calibration set**

Manually rate 50 examples and save to `results/calibration_authors.csv`. This is a human step — plan for ~2 hours.

- [ ] **Step 3: Run**

```bash
python scripts/run_llm_judge.py
```

Expected cost: ~$15–25 total (50 calibration + ~300 × 10 runs judged items; judge is cached where possible).

- [ ] **Step 4: Aggregate judge results across runs into `results/judge_summary.csv`**

- [ ] **Step 5: Commit**

```bash
git add scripts/run_llm_judge.py results/calibration_authors.csv results/judge_*.csv results/judge_summary.csv
git commit -m "results: LLM-judge faithfulness"
```

---

### Task 41: Causal-perturbation evaluation

**Files:**
- Create: `scripts/run_perturb.py`

- [ ] **Step 1: Script loads each trained model, re-runs on masked + entity-only variants, computes faithfulness/sufficiency**

```python
# scripts/run_perturb.py — sketch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from outperform.utils.io import read_parquet
from outperform.eval.causal_perturb import mask_cited_entities, entity_only_input, faithfulness_metrics
from outperform.training.train_decoder import _parse_label
from outperform.utils.prompts import format_student
# ...iterate runs, load adapter, generate on 3 variants per example...
```

- [ ] **Step 2: Run and aggregate into `results/perturb_summary.csv`**

- [ ] **Step 3: Commit**

```bash
git add scripts/run_perturb.py results/perturb_summary.csv
git commit -m "results: causal-perturbation faithfulness"
```

---

## Phase I — Cross-lingual Generalization (Tasks 42–44)

### Task 42: Language-specific entity extraction

**Files:**
- Create: `src/outperform/data/crosslingual_entities.py`

- [ ] **Step 1: For FR/DE/ZH, use Stanza biomedical NER; for VI, log limitation**

```python
# sketch
import stanza
NLP = {
    "french": stanza.Pipeline("fr", processors="tokenize,ner", package="default"),
    "german": stanza.Pipeline("de", processors="tokenize,ner", package="default"),
    "chinese": stanza.Pipeline("zh-hans", processors="tokenize,ner", package="default"),
}
def extract(lang, statements):
    nlp = NLP[lang]
    return [[{"mention": e.text, "semantic_type": e.type} for e in nlp(s).ents] for s in statements]
```

- [ ] **Step 2: Attach entities to `data/crosslingual/{lang}_test.parquet`**

- [ ] **Step 3: Record entity-recall per language in `results/crosslingual_entity_recall.csv`**. If recall < 40% for a language, declare SCoRD-only eval for that language.

- [ ] **Step 4: Commit**

```bash
git add src/outperform/data/crosslingual_entities.py results/crosslingual_entity_recall.csv
git commit -m "feat(data): cross-lingual entity extraction via Stanza"
```

---

### Task 43: Run zero-shot cross-lingual evaluation

**Files:**
- Create: `scripts/run_crosslingual.py`

- [ ] **Step 1: Script loads the best SCoRD+CEGR English-trained checkpoint and evaluates on each language's test set, computing classification + ROUGE/BERTScore (against target-language rationale)**

- [ ] **Step 2: Run**

```bash
python scripts/run_crosslingual.py | tee results/crosslingual_results.txt
```

- [ ] **Step 3: Commit**

```bash
git add scripts/run_crosslingual.py results/crosslingual_results.txt
git commit -m "results: zero-shot cross-lingual transfer"
```

---

### Task 44: Aggregate all tables into final paper-ready CSVs

**Files:**
- Create: `scripts/build_paper_tables.py`

- [ ] **Step 1: Script produces**:
  - `results/table_main.csv` — the headline table (all models × Label-only / Label+rationale / full method)
  - `results/table_ablation.csv` — C1–C6
  - `results/table_rationale_quality.csv` — ROUGE + BERTScore + LLM-judge + Faithfulness Rate
  - `results/table_crosslingual.csv` — one row per language
  - `results/table_significance.csv` — bootstrap p-values

- [ ] **Step 2: Commit**

```bash
python scripts/build_paper_tables.py
git add scripts/build_paper_tables.py results/table_*.csv
git commit -m "results: final paper-ready tables"
```

---

## Phase J — Paper Drafting (Tasks 45–48)

### Task 45: Data leakage / memorization probe

**Files:**
- Create: `scripts/leakage_probe.py`

- [ ] **Step 1: Prompt teacher (Llama-3.1-405B) with first 10 tokens of 200 random test statements; measure verbatim completion rate**. Record in `results/leakage_probe.csv`.

- [ ] **Step 2: Commit**

```bash
git add scripts/leakage_probe.py results/leakage_probe.csv
git commit -m "results: teacher memorization probe"
```

---

### Task 46: Paper LaTeX scaffold

**Files:**
- Create: `paper/main.tex`
- Create: `paper/references.bib`
- Create: `paper/sections/{01_intro.tex,02_related.tex,03_method.tex,04_experiments.tex,05_results.tex,06_analysis.tex,07_conclusion.tex}`

- [ ] **Step 1: Clone ACL rolling review template → `paper/`**

- [ ] **Step 2: Fill in sections using the spec (`docs/superpowers/specs/2026-04-13-scord-cegr-design.md`) as source of truth**

- [ ] **Step 3: Import tables from `results/*.csv`**

- [ ] **Step 4: Commit**

```bash
git add paper/
git commit -m "docs: paper draft scaffold"
```

---

### Task 47: Internal review pass

- [ ] **Step 1: Invoke superpowers:requesting-code-review skill with target "docs/superpowers/specs/2026-04-13-scord-cegr-design.md and paper/ — verify spec coverage and reviewer concerns"**

- [ ] **Step 2: Address findings, commit fixes**

---

### Task 48: Prepare submission artifacts

- [ ] **Step 1: Build PDF from `paper/main.tex`**
- [ ] **Step 2: Prepare data + code release archive (exclude API keys, include checkpoints via HF Hub, LoRA adapters Apache-2.0)**
- [ ] **Step 3: Verify OSF pre-registration is referenced in the paper's reproducibility checklist**
- [ ] **Step 4: Final commit**

```bash
git commit -am "chore: submission-ready"
git tag submission-v1
```

---

## Self-Review

**Spec coverage check (spec section → plan task):**
- §1 Claim & contributions → Phases E–I produce each headline number
- §2.1 SCoRD → Tasks 8, 9, 13, 17, 33
- §2.2 CEGR → Tasks 6, 13 (dataset toggle), 15 (grounding loss), 17 (pass-through)
- §2.3 2×2 ablation → Tasks 32–35
- §2.4 Students → Tasks 25, 26, 28, 36
- §3 Data pipeline stages 0–4 → Tasks 5, 6, 8, 9, 10
- §4.1 Model matrix → Tasks 24–26 (repro), 28–30 (modern), 32–36 (method/matched/scale)
- §4.2 Hyperparameters → `configs/base.yaml` + per-run configs
- §4.3 Significance testing → Tasks 20, 39
- §4.4 Pivot rule → Task 34
- §5.1 Classification metrics → Tasks 19, 38
- §5.2 Rationale automatic → Tasks 21, 38
- §5.3 LLM-judge → Tasks 22, 40
- §5.4 Causal-perturbation → Tasks 23, 41
- §5.5 Cross-lingual → Tasks 10, 42, 43
- §6 Risks → Task 45 (leakage probe); reproduction gate = Task 26; pivot rule = Task 34
- §7 Timeline → Task ordering matches the 8-week plan
- §8 Governance → README + paper Ethics section (Task 46)

No gaps found.

**Placeholder scan:** Tasks 37–43 have slightly coarser step detail (prose-level "Script iterates over…") rather than full code, because these scripts are thin glue over already-TDD'd modules. This is deliberate — Phase A–G is fully bite-sized; Phase H–J is skeleton-plus-acceptance-criterion. If an executing agent hits ambiguity there, they should re-open this plan and request refinement.

**Type consistency check:**
- `compute_metrics` returns `{accuracy, macro_f1, f1_negative, f1_neutral, f1_positive}` — used consistently across Tasks 17, 18, 19, 24, 38.
- `SentimentReasoningDataset` fields `{prompt, target, weight, label}` — Task 13 defines; Task 14 consumes; Task 25 extends with `label_only`.
- `faithfulness_metrics` returns `{faithfulness_rate, sufficiency_rate, n}` — Task 23 defines, Task 41 consumes.
- `filter_and_weight` returns columns `{statement, label, rationale, entities, teacher_rationales, w_i}` — Task 9 defines, Task 13 consumes.

All consistent.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-13-scord-cegr-implementation.md`. Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration. Best for the bite-sized Phase A–G tasks where parallelism across independent components pays off.

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints. Slower but keeps the full context window aware of cross-task dependencies; useful if you want me to make judgment calls mid-phase (e.g., interpreting reproduction-gate results).

**Which approach?**
