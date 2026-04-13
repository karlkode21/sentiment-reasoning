from __future__ import annotations
from rouge_score import rouge_scorer


def rouge_bertscore(gold: list[str], pred: list[str]) -> dict:
    """Compute ROUGE-{1,2,L,Lsum} and BERTScore-F1 (roberta-large)."""
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True
    )
    agg = {"rouge1": [], "rouge2": [], "rougeL": [], "rougeLsum": []}
    for g, p in zip(gold, pred):
        scores = scorer.score(g, p)
        for k in agg:
            agg[k].append(scores[k].fmeasure)
    out = {k: sum(v) / max(len(v), 1) for k, v in agg.items()}

    # BERTScore is optional at import time (heavy model download)
    import bert_score
    _, _, F = bert_score.score(pred, gold, lang="en", model_type="roberta-large", verbose=False)
    out["bertscore_f1"] = float(F.mean())
    return out
