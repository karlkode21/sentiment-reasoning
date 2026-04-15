from __future__ import annotations
from dataclasses import dataclass
import torch
from transformers import PreTrainedTokenizer


@dataclass
class CausalLMCollator:
    """Collator for causal-LM fine-tuning with prompt masking.

    Tokenizes prompts and targets *separately* and concatenates at the token
    level. This avoids three subtle bugs:

      1. String-level concatenation can cause tokenization drift at the
         prompt/target boundary (e.g. " " merging with the first target token
         under SentencePiece) and misalign the prompt-length mask.
      2. If `tokenizer.pad_token_id == tokenizer.eos_token_id` (common for
         Mistral/Llama where pad_token is None and we fall back to eos), then
         `labels[input_ids == pad_id] = -100` also masks every real EOS. The
         model never learns to stop and at inference keeps generating until
         `max_new_tokens`, producing hallucinated continuations.
      3. For left-padded tokenizers, the real-token region is offset — prompt
         masking must account for that offset explicitly.

    We therefore:
      - tokenize the prompt with `add_special_tokens=True` (gets BOS if the
        model uses one),
      - tokenize the target with `add_special_tokens=False` and append a
        literal EOS token id,
      - concatenate ids, truncate, then pad with prompt-aware label masking.
    """

    tokenizer: PreTrainedTokenizer
    max_len: int = 512
    answer_sep: str = "\nAnswer: "

    def __call__(self, batch: list[dict]) -> dict:
        tok = self.tokenizer
        pad_id = tok.pad_token_id
        if pad_id is None:
            pad_id = tok.eos_token_id
        eos_id = tok.eos_token_id
        padding_side = getattr(tok, "padding_side", "right")

        prompt_ids_list: list[list[int]] = []
        target_ids_list: list[list[int]] = []
        for b in batch:
            prompt_text = b["prompt"] + self.answer_sep
            p_ids = tok(prompt_text, add_special_tokens=True)["input_ids"]
            t_ids = tok(b["target"], add_special_tokens=False)["input_ids"]
            if eos_id is not None and (len(t_ids) == 0 or t_ids[-1] != eos_id):
                t_ids = t_ids + [eos_id]
            prompt_ids_list.append(list(p_ids))
            target_ids_list.append(list(t_ids))

        # Build full sequences and truncate from the right (drop target overflow,
        # never the prompt — if the prompt alone exceeds max_len the example is
        # truncated but we keep at least one target position).
        full_ids: list[list[int]] = []
        prompt_lens: list[int] = []
        for p_ids, t_ids in zip(prompt_ids_list, target_ids_list):
            budget = self.max_len
            if len(p_ids) >= budget:
                # Pathological: prompt alone exceeds max_len — truncate prompt
                # from the left to leave room for at least 8 target tokens.
                keep = max(budget - 8, 1)
                p_ids = p_ids[-keep:]
            remaining = budget - len(p_ids)
            t_ids_trunc = t_ids[:remaining]
            full_ids.append(p_ids + t_ids_trunc)
            prompt_lens.append(len(p_ids))

        max_length = max(len(ids) for ids in full_ids)

        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for ids, pl in zip(full_ids, prompt_lens):
            # Unpadded labels: -100 on prompt positions, real ids on target.
            lbl = [-100] * pl + ids[pl:]
            pad_len = max_length - len(ids)
            if padding_side == "left":
                input_ids.append([pad_id] * pad_len + ids)
                attention_mask.append([0] * pad_len + [1] * len(ids))
                labels.append([-100] * pad_len + lbl)
            else:
                input_ids.append(ids + [pad_id] * pad_len)
                attention_mask.append([1] * len(ids) + [0] * pad_len)
                labels.append(lbl + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "weights": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
            "gold_labels": [b["label"] for b in batch],
            "entities": [b["entities"] for b in batch],
            "prompts": [b["prompt"] + self.answer_sep for b in batch],
        }
