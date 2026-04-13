from outperform.eval.causal_perturb import (
    mask_cited_entities,
    entity_only_input,
    faithfulness_metrics,
)


def test_mask_cited_entities_replaces_mentions():
    statement = "The patient has a fever and took aspirin"
    rationale = "Fever is a negative sign"
    masked = mask_cited_entities(statement, rationale, entities=[
        {"mention": "fever"}, {"mention": "aspirin"},
    ])
    assert "[MASK]" in masked
    assert "fever" not in masked.lower()


def test_entity_only_input_joins_mentions():
    assert entity_only_input([{"mention": "fever"}, {"mention": "aspirin"}]) == "fever. aspirin"
    assert entity_only_input([]) == "[NONE]"


def test_faithfulness_metrics_shape():
    records = [
        {"original_pred": "NEGATIVE", "masked_pred": "NEUTRAL", "entity_only_pred": "NEGATIVE"},
        {"original_pred": "POSITIVE", "masked_pred": "POSITIVE", "entity_only_pred": "POSITIVE"},
    ]
    m = faithfulness_metrics(records)
    assert m["faithfulness_rate"] == 0.5
    assert m["sufficiency_rate"] == 1.0
    assert m["n"] == 2
