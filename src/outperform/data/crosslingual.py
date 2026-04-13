from __future__ import annotations
from pathlib import Path
import pandas as pd

from outperform.utils.io import write_parquet

OUT_DIR = Path("data/crosslingual")
# HuggingFace dataset config names — may need adjustment depending on the actual
# structure of leduckhai/Sentiment-Reasoning. If load_dataset(config=...) fails,
# inspect the hub page for the correct split/config names.
LANGUAGES = ("french", "german", "chinese", "vietnamese")


def normalize_language_split(df: pd.DataFrame) -> pd.DataFrame:
    if "transcript" in df.columns:
        df = df.rename(columns={"transcript": "statement"})
    df = df.copy()
    df["label"] = df["sentiment"].astype(str).str.upper().str.strip()
    cols = [c for c in ("statement", "label", "rationale") if c in df.columns]
    return df[cols]


def main() -> None:
    from datasets import load_dataset
    for lang in LANGUAGES:
        try:
            ds = load_dataset("leduckhai/Sentiment-Reasoning", name=lang, split="test")
        except Exception as e:
            print(f"[warn] could not load {lang}: {e}")
            continue
        df = normalize_language_split(ds.to_pandas())
        write_parquet(df, OUT_DIR / f"{lang}_test.parquet")
        print(f"{lang}: {len(df)} rows")


if __name__ == "__main__":
    main()
