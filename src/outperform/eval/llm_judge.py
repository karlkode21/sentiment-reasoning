from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from outperform.utils.logging import JsonlLogger
from outperform.utils.prompts import format_judge
from outperform.utils.openrouter import make_client, DEFAULT_JUDGE_MODEL


def judge_rationales(
    df: pd.DataFrame,
    client=None,
    model: str = DEFAULT_JUDGE_MODEL,
    log_path: Path | None = None,
) -> pd.DataFrame:
    """Expects columns: statement, predicted_label, predicted_rationale.

    Uses OpenRouter (OpenAI-compatible chat.completions API) to call the judge
    model. Default is Claude Opus via OpenRouter; override via DEFAULT_JUDGE_MODEL
    or the `model` argument.
    """
    client = client or make_client()
    logger = JsonlLogger(log_path) if log_path else None
    scores = []
    for idx, row in tqdm(list(df.iterrows()), desc="judge"):
        prompt = format_judge(
            statement=row["statement"],
            label=row["predicted_label"],
            rationale=row["predicted_rationale"],
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0,
        )
        text = resp.choices[0].message.content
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
