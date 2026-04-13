from __future__ import annotations
import json
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

from outperform.utils.io import read_parquet, write_parquet
from outperform.utils.logging import JsonlLogger
from outperform.utils.prompts import format_teacher

ENTITY_DIR = Path("data/entities")
OUT_DIR = Path("data/teacher")
LOG_FILE = Path("logs/teacher_generations.jsonl")
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo"


def _make_client():
    load_dotenv()
    from together import Together
    return Together(api_key=os.environ["TOGETHER_API_KEY"])


def generate_rationales(
    df: pd.DataFrame,
    k: int,
    client,
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 120,
    logger: JsonlLogger | None = None,
) -> pd.DataFrame:
    """Generate k rationale samples per row; returns long-form DataFrame with k rows per input row."""
    rows = []
    for idx, row in tqdm(list(df.iterrows()), desc="teacher"):
        prompt = format_teacher(row["statement"], row.get("entities", []))
        for sample_id in range(k):
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=0.95,
                max_tokens=max_tokens,
                seed=1000 * int(idx) + sample_id,
            )
            content = resp.choices[0].message.content
            try:
                parsed = json.loads(content[content.find("{") : content.rfind("}") + 1])
                teacher_label = str(parsed.get("label", "")).upper()
                teacher_rationale = str(parsed.get("rationale", ""))
            except Exception:
                teacher_label = ""
                teacher_rationale = content
            record = {
                "example_id": int(idx),
                "sample_id": sample_id,
                "teacher_label": teacher_label,
                "teacher_rationale": teacher_rationale,
                "raw": content,
            }
            rows.append(record)
            if logger is not None:
                logger.write({"model": model, **record})
    return pd.DataFrame(rows)


def main() -> None:
    train = read_parquet(ENTITY_DIR / "train.parquet")
    dev = read_parquet(ENTITY_DIR / "dev.parquet")
    client = _make_client()
    logger = JsonlLogger(LOG_FILE)

    train_out = generate_rationales(train, k=8, client=client, model=DEFAULT_MODEL, logger=logger)
    dev_out = generate_rationales(dev, k=8, client=client, model=DEFAULT_MODEL, logger=logger)

    write_parquet(train_out, OUT_DIR / "train_rationales.parquet")
    write_parquet(dev_out, OUT_DIR / "dev_rationales.parquet")
    print(f"generated train={len(train_out)} dev={len(dev_out)}")


if __name__ == "__main__":
    main()
