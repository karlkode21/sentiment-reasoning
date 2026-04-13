import json
from unittest.mock import MagicMock
import pandas as pd

from outperform.data.teacher import generate_rationales


def _fake_response(label: str, rationale: str):
    msg = MagicMock()
    msg.content = json.dumps({"label": label, "rationale": rationale})
    choice = MagicMock(message=msg)
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def test_generate_rationales_returns_k_per_row():
    df = pd.DataFrame({
        "statement": ["pt has fever"],
        "label": ["NEGATIVE"],
        "rationale": ["fever"],
        "entities": [[{"mention": "fever", "CUI": "C0015967", "semantic_type": "T184", "score": 0.99}]],
    })
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _fake_response("NEGATIVE", f"r{i}") for i in range(4)
    ]
    out = generate_rationales(df, k=4, client=client, model="dummy", temperature=0.7)
    assert len(out) == 4
    assert {"example_id", "teacher_label", "teacher_rationale"}.issubset(out.columns)
    assert (out["teacher_label"] == "NEGATIVE").all()
