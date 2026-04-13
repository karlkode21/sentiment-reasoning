from outperform.eval.bootstrap import paired_bootstrap


def test_bootstrap_detects_clear_difference():
    gold = ["POSITIVE"] * 50 + ["NEGATIVE"] * 50
    a_pred = gold[:]
    b_pred = ["NEGATIVE"] * 100
    p = paired_bootstrap(gold, a_pred, b_pred, n_resamples=500, seed=0)
    assert p < 0.05


def test_bootstrap_no_difference_on_identical():
    gold = ["POSITIVE"] * 100
    p = paired_bootstrap(gold, gold, gold, n_resamples=200, seed=0)
    assert p > 0.05
