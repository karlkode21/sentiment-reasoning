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
