from __future__ import annotations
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
    return "[" + ", ".join(f"{e['mention']}:{e.get('semantic_type', '?')}" for e in entities) + "]"


def format_teacher(statement: str, entities) -> str:
    return TEACHER_PROMPT.format(statement=statement, entities=_format_entities(entities))


def format_judge(statement: str, label: str, rationale: str) -> str:
    return JUDGE_PROMPT.format(statement=statement, label=label, rationale=rationale)


def format_student(statement: str, entities: Optional[list], cegr: bool) -> str:
    if cegr:
        return STUDENT_PROMPT_CEGR.format(statement=statement, entities=_format_entities(entities))
    return STUDENT_PROMPT_PLAIN.format(statement=statement)
