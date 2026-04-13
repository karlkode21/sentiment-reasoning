from __future__ import annotations
import json
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

from outperform.utils.logging import JsonlLogger
from outperform.utils.prompts import format_judge

JUDGE_MODEL = "claude-opus-4-6"


def _make_client():
    load_dotenv()
    from anthropic import Anthropic
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def judge_rationales(
    df: pd.DataFrame,
    client=None,
    model: str = JUDGE_MODEL,
    log_path: Path | None = None,
) -> pd.DataFrame:
    """Expects columns: statement, predicted_label, predicted_rationale."""
    client = client or _make_client()
    logger = JsonlLogger(log_path) if log_path else None
    scores = []
    for idx, row in tqdm(list(df.iterrows()), desc="judge"):
        prompt = format_judge(
            statement=row["statement"],
            label=row["predicted_label"],
            rationale=row["predicted_rationale"],
        )
        resp = client.messages.create(
            model=model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text
        try:
            parsed = json.loads(text[text.find("{") : text.rfind("}") + 1])
        except Exception:
            parsed = {
                "transcript_faithfulness": 0,
                "label_support": 0,
                "clinical_plausibility": 0,
            }
        scores.append(parsed)
        if logger:
            logger.write({"idx": int(idx), "raw": text, **parsed})
    return pd.DataFrame(scores)


def calibration_spearman(author_scores: pd.DataFrame, judge_scores: pd.DataFrame) -> float:
    from scipy.stats import spearmanr
    cols = ["transcript_faithfulness", "label_support", "clinical_plausibility"]
    a = author_scores[cols].values.ravel()
    b = judge_scores[cols].values.ravel()
    return float(spearmanr(a, b).statistic)
