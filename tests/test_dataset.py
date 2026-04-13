import pandas as pd

from outperform.training.dataset import SentimentReasoningDataset


def _base_df():
    return pd.DataFrame({
        "statement": ["fever"],
        "label": ["NEGATIVE"],
        "rationale": ["fever is bad"],
        "entities": [[{"mention": "fever", "semantic_type": "T184"}]],
        "teacher_rationales": [["fever causes concern"]],
        "w_i": [1.0],
    })


def test_dataset_cegr_off_no_entities_in_prompt():
    ds = SentimentReasoningDataset(_base_df(), cegr=False, use_scord=False)
    item = ds[0]
    assert "Clinical entities" not in item["prompt"]
    assert "NEGATIVE" in item["target"]


def test_dataset_cegr_on_has_entities():
    ds = SentimentReasoningDataset(_base_df(), cegr=True, use_scord=False)
    assert "Clinical entities" in ds[0]["prompt"]


def test_scord_falls_back_to_human_when_empty():
    df = pd.DataFrame({
        "statement": ["a"],
        "label": ["NEGATIVE"],
        "rationale": ["human rat"],
        "entities": [[]],
        "teacher_rationales": [[]],
        "w_i": [0.0],
    })
    ds = SentimentReasoningDataset(df, cegr=False, use_scord=True)
    assert "human rat" in ds[0]["target"]
    assert ds[0]["weight"] == 1.0


def test_label_only_target():
    ds = SentimentReasoningDataset(_base_df(), cegr=False, use_scord=False, label_only=True)
    assert ds[0]["target"] == "NEGATIVE"
