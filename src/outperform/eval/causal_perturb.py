from __future__ import annotations
import re


def mask_cited_entities(statement: str, rationale: str, entities: list[dict]) -> str:
    rationale_l = rationale.lower()
    cited = [e["mention"] for e in entities if e["mention"].lower() in rationale_l]
    masked = statement
    for ent in cited:
        masked = re.sub(re.escape(ent), "[MASK]", masked, flags=re.IGNORECASE)
    return masked


def entity_only_input(entities: list[dict]) -> str:
    return ". ".join(e["mention"] for e in entities) or "[NONE]"


def faithfulness_metrics(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"faithfulness_rate": 0.0, "sufficiency_rate": 0.0, "n": 0}
    flips = sum(1 for r in records if r["original_pred"] != r["masked_pred"])
    same = sum(1 for r in records if r["original_pred"] == r["entity_only_pred"])
    return {
        "faithfulness_rate": flips / n,
        "sufficiency_rate": same / n,
        "n": n,
    }
