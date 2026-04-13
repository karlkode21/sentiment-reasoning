from outperform.eval.classification import compute_metrics


def test_perfect_predictions_have_f1_one():
    gold = ["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE"]
    m = compute_metrics(gold, gold[:])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0


def test_mixed_predictions():
    gold = ["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE"]
    pred = ["NEUTRAL", "NEGATIVE", "NEUTRAL", "POSITIVE"]
    m = compute_metrics(gold, pred)
    assert m["accuracy"] == 0.75
    assert 0 < m["macro_f1"] < 1
    assert "f1_positive" in m
