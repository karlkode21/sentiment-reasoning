"""Regression tests for CausalLMCollator.

The primary bug we guard against: when pad_token_id == eos_token_id (common
for Mistral/Llama where pad_token is None and we fall back to eos), the EOS
token in the target must still be included in labels so the model learns to
stop generating. Otherwise generation runs away and hallucinates continuations.
"""
import torch
from transformers import AutoTokenizer

from outperform.training.collator import CausalLMCollator


def _item(prompt: str, target: str, label: str = "POSITIVE") -> dict:
    return {
        "prompt": prompt,
        "target": target,
        "weight": 1.0,
        "label": label,
        "entities": [],
    }


def _make_tokenizer(padding_side: str = "right"):
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token  # forces pad_token_id == eos_token_id
    tok.padding_side = padding_side
    return tok


def test_eos_token_is_not_masked_when_pad_equals_eos():
    tok = _make_tokenizer("right")
    c = CausalLMCollator(tokenizer=tok, max_len=64)
    batch = c([_item("hello world", "foo bar")])

    input_ids = batch["input_ids"][0]
    attn = batch["attention_mask"][0]
    labels = batch["labels"][0]

    # The final non-padded position should be the EOS id we appended.
    last_real = int(attn.sum().item()) - 1
    assert input_ids[last_real].item() == tok.eos_token_id
    # Critically: that EOS must appear in labels (not masked to -100).
    assert labels[last_real].item() == tok.eos_token_id


def test_prompt_tokens_are_masked_but_target_tokens_are_not():
    tok = _make_tokenizer("right")
    c = CausalLMCollator(tokenizer=tok, max_len=64)
    batch = c([_item("statement about patient", "POSITIVE rationale")])

    labels = batch["labels"][0]
    attn = batch["attention_mask"][0]
    # The prompt section must be all -100.
    assert labels[0].item() == -100
    # At least one non-prompt, non-pad position must have a real token id.
    non_prompt_non_pad = [
        i for i in range(len(labels))
        if labels[i].item() != -100 and attn[i].item() == 1
    ]
    assert len(non_prompt_non_pad) >= 2  # at least target tokens + eos


def test_padding_positions_are_masked():
    tok = _make_tokenizer("right")
    c = CausalLMCollator(tokenizer=tok, max_len=64)
    batch = c([
        _item("a", "b"),
        _item("much longer prompt here indeed now", "short target"),
    ])
    labels = batch["labels"]
    attn = batch["attention_mask"]
    # Everywhere attention_mask==0 (padding), labels must be -100.
    assert (labels[attn == 0] == -100).all().item()


def test_left_padding_offsets_correctly():
    tok = _make_tokenizer("left")
    c = CausalLMCollator(tokenizer=tok, max_len=64)
    batch = c([
        _item("a", "b"),
        _item("much longer prompt here indeed now", "short target"),
    ])
    input_ids = batch["input_ids"]
    attn = batch["attention_mask"]
    labels = batch["labels"]

    # In a left-padded batch, the shorter example has pads at the START.
    # Those positions must be -100 in labels and 0 in the attention mask.
    short_row_attn = attn[0]
    first_real_idx = int((short_row_attn == 1).nonzero(as_tuple=True)[0][0].item())
    assert first_real_idx > 0  # actually padded on the left
    # All positions to the left of first_real_idx should be masked
    assert (labels[0, :first_real_idx] == -100).all().item()
    assert (short_row_attn[:first_real_idx] == 0).all().item()
    # The last real token is the EOS we appended, and it should NOT be masked
    last_real = len(short_row_attn) - 1  # left padding → EOS at end
    assert short_row_attn[last_real].item() == 1
    assert labels[0, last_real].item() == tok.eos_token_id
