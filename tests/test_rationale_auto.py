"""Smoke test for ROUGE only; skips BERTScore (heavy download) in offline CI.

On the server, a full call to `rouge_bertscore` will also compute BERTScore.
"""
from rouge_score import rouge_scorer


def test_rouge_identical_is_one():
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    scores = scorer.score("the patient has a fever", "the patient has a fever")
    assert scores["rouge1"].fmeasure > 0.99
    assert scores["rougeL"].fmeasure > 0.99
