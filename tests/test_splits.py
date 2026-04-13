import pandas as pd

from outperform.data.splits import load_raw, build_splits, LABELS


def test_labels_normalized():
    df = pd.DataFrame({
        "statement": ["a", "b", "c"],
        "sentiment": ["Positive", "NEGATIVE", "neutral"],
        "rationale": ["r1", "r2", "r3"],
    })
    out = load_raw(df)
    assert set(out["label"].unique()).issubset(set(LABELS))


def test_build_splits_stratified():
    raw = pd.DataFrame({
        "statement": [f"s{i}" for i in range(100)],
        "label": ["NEUTRAL"] * 50 + ["NEGATIVE"] * 30 + ["POSITIVE"] * 20,
        "rationale": [f"r{i}" for i in range(100)],
    })
    train, dev = build_splits(raw, dev_frac=0.1, seed=42)
    assert len(train) + len(dev) == 100
    assert len(dev) == 10
    assert abs((train["label"] == "NEUTRAL").mean() - 0.5) < 0.06


def test_no_duplicate_statements():
    raw = pd.DataFrame({
        "statement": ["a", "a", "b"],
        "sentiment": ["NEUTRAL", "POSITIVE", "NEGATIVE"],
        "rationale": ["r1", "r2", "r3"],
    })
    out = load_raw(raw)
    assert len(out) == 2
