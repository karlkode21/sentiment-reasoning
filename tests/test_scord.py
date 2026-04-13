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
        "teacher_label": [
            "NEGATIVE", "NEGATIVE", "NEUTRAL", "NEGATIVE",
            "POSITIVE", "POSITIVE", "POSITIVE", "POSITIVE",
        ],
        "teacher_rationale": [f"r{i}" for i in range(8)],
    })
    out = filter_and_weight(entities_df, teacher_df, k=4)
    assert len(out) == 2
    assert out.iloc[0]["w_i"] == 0.75
    assert out.iloc[1]["w_i"] == 1.0
    assert len(out.iloc[0]["teacher_rationales"]) == 3
    assert len(out.iloc[1]["teacher_rationales"]) == 4


def test_zero_survivors_still_preserves_row():
    entities_df = pd.DataFrame({
        "statement": ["a"],
        "label": ["NEGATIVE"],
        "rationale": ["ra"],
        "entities": [[]],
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
