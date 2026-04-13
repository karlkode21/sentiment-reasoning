from __future__ import annotations
import random
import pandas as pd
from torch.utils.data import Dataset

from outperform.utils.prompts import format_student


class SentimentReasoningDataset(Dataset):
    """Wraps a parquet-loaded DataFrame for causal-LM fine-tuning.

    Columns expected: statement, label, rationale, entities, teacher_rationales, w_i.
    If SCoRD columns are missing, they default to empty/1.0 at construction time.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        cegr: bool,
        use_scord: bool,
        label_only: bool = False,
        seed: int = 42,
    ):
        df = df.reset_index(drop=True).copy()
        if "entities" not in df.columns:
            df["entities"] = [[] for _ in range(len(df))]
        if "teacher_rationales" not in df.columns:
            df["teacher_rationales"] = [[] for _ in range(len(df))]
        if "w_i" not in df.columns:
            df["w_i"] = 1.0
        self.df = df
        self.cegr = cegr
        self.use_scord = use_scord
        self.label_only = label_only
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _pick_rationale(self, row) -> str:
        if self.use_scord and len(row["teacher_rationales"]) > 0:
            return self.rng.choice(row["teacher_rationales"])
        return row["rationale"]

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        prompt = format_student(
            statement=row["statement"],
            entities=row["entities"] if self.cegr else None,
            cegr=self.cegr,
        )
        if self.label_only:
            target = row["label"]
        else:
            rationale = self._pick_rationale(row)
            target = f"{row['label']} {rationale}"

        if self.use_scord and row["w_i"] > 0:
            weight = float(row["w_i"])
        else:
            weight = 1.0

        return {
            "prompt": prompt,
            "target": target,
            "weight": weight,
            "label": row["label"],
            "entities": list(row["entities"]),
        }
