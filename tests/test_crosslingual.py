import pandas as pd

from outperform.data.crosslingual import normalize_language_split


def test_normalize_keeps_three_columns():
    raw = pd.DataFrame({
        "transcript": ["foo"],
        "sentiment": ["positive"],
        "rationale": ["r"],
    })
    out = normalize_language_split(raw)
    assert "statement" in out.columns
    assert "label" in out.columns
    assert "rationale" in out.columns
    assert out.iloc[0]["label"] == "POSITIVE"
