from __future__ import annotations
from dataclasses import dataclass
import torch
from transformers import PreTrainedTokenizer


@dataclass
class CausalLMCollator:
    tokenizer: PreTrainedTokenizer
    max_len: int = 512
    answer_sep: str = "\nAnswer: "

    def __call__(self, batch: list[dict]) -> dict:
        prompts = [b["prompt"] + self.answer_sep for b in batch]
        targets = [b["target"] + self.tokenizer.eos_token for b in batch]
        full = [p + t for p, t in zip(prompts, targets)]

        enc = self.tokenizer(
            full,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"]
        labels = input_ids.clone()

        prompt_lens = [
            len(self.tokenizer(p, add_special_tokens=False)["input_ids"])
            for p in prompts
        ]
        for i, pl in enumerate(prompt_lens):
            labels[i, : min(pl, labels.shape[1])] = -100

        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels[input_ids == pad_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "weights": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
            "gold_labels": [b["label"] for b in batch],
            "entities": [b["entities"] for b in batch],
            "prompts": prompts,
        }
