from __future__ import annotations
from peft import LoraConfig, TaskType


def build_lora_config(r: int = 16, alpha: int | None = None, dropout: float = 0.05) -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha or 2 * r,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
