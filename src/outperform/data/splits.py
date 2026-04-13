from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from outperform.utils.io import write_parquet

LABELS = ("POSITIVE", "NEUTRAL", "NEGATIVE")

RAW_TRAIN = Path("train-dataset.csv")
RAW_TEST = Path("test-dataset.csv")
OUT_DIR = Path("data/splits")


def load_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["sentiment"].astype(str).str.upper().str.strip()
    unknown = set(df["label"].unique()) - set(LABELS)
    if unknown:
        raise ValueError(f"unexpected labels: {unknown}")
    df = df.drop_duplicates(subset=["statement"]).reset_index(drop=True)
    return df[["statement", "label", "rationale"]]


def build_splits(train_raw: pd.DataFrame, dev_frac: float = 0.1, seed: int = 42):
    train, dev = train_test_split(
        train_raw,
        test_size=dev_frac,
        stratify=train_raw["label"],
        random_state=seed,
    )
    return train.reset_index(drop=True), dev.reset_index(drop=True)


def main() -> None:
    train_raw = load_raw(pd.read_csv(RAW_TRAIN))
    test = load_raw(pd.read_csv(RAW_TEST))

    overlap = set(train_raw["statement"]) & set(test["statement"])
    if overlap:
        raise RuntimeError(f"{len(overlap)} statements leak between train and test")

    train, dev = build_splits(train_raw, dev_frac=0.1, seed=42)

    write_parquet(train, OUT_DIR / "train.parquet")
    write_parquet(dev, OUT_DIR / "dev.parquet")
    write_parquet(test, OUT_DIR / "test.parquet")

    print(f"train={len(train)} dev={len(dev)} test={len(test)}")


if __name__ == "__main__":
    main()
