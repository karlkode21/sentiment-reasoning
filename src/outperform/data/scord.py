from __future__ import annotations
from pathlib import Path
import pandas as pd

from outperform.utils.io import read_parquet, write_parquet

ENTITY_DIR = Path("data/entities")
TEACHER_DIR = Path("data/teacher")
OUT_DIR = Path("data/scord")


def filter_and_weight(entities_df: pd.DataFrame, teacher_df: pd.DataFrame, k: int) -> pd.DataFrame:
    entities_df = entities_df.reset_index(drop=True).copy()
    entities_df["example_id"] = entities_df.index

    def _agg(group: pd.DataFrame) -> pd.Series:
        gold = entities_df.loc[group.name, "label"]
        matching = group[group["teacher_label"] == gold]
        return pd.Series(
            {
                "teacher_rationales": matching["teacher_rationale"].tolist(),
                "w_i": len(matching) / k,
            }
        )

    agg = teacher_df.groupby("example_id").apply(_agg).reset_index()
    out = entities_df.merge(agg, on="example_id", how="left")
    out["teacher_rationales"] = out["teacher_rationales"].apply(lambda x: x if isinstance(x, list) else [])
    out["w_i"] = out["w_i"].fillna(0.0)
    return out[["statement", "label", "rationale", "entities", "teacher_rationales", "w_i"]]


def main() -> None:
    for split in ("train", "dev"):
        ents = read_parquet(ENTITY_DIR / f"{split}.parquet")
        teacher = read_parquet(TEACHER_DIR / f"{split}_rationales.parquet")
        out = filter_and_weight(ents, teacher, k=8)
        write_parquet(out, OUT_DIR / f"{split}_final.parquet")
        print(
            f"{split}: mean w_i={out['w_i'].mean():.3f}, "
            f"zero-survivor fraction={(out['w_i'] == 0).mean():.3f}"
        )


if __name__ == "__main__":
    main()
