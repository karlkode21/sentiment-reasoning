from __future__ import annotations
import torch
import torch.nn.functional as F


def weighted_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Per-example-weighted causal LM loss; ignores label positions set to -100."""
    B, T, V = logits.shape
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    flat_logits = shift_logits.view(-1, V)
    flat_labels = shift_labels.view(-1)
    token_loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="none")
    token_loss = token_loss.view(B, T - 1)
    valid = (shift_labels != -100).float()
    per_example = (token_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
    return (per_example * weights.to(per_example.device)).mean()


def grounding_reward(generated_texts: list[str], entity_lists: list[list[dict]]) -> torch.Tensor:
    """Binary per-example reward: 1.0 if any listed entity mention appears in the generation."""
    rewards = []
    for text, ents in zip(generated_texts, entity_lists):
        text_l = text.lower()
        if ents and any(e["mention"].lower() in text_l for e in ents):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return torch.tensor(rewards, dtype=torch.float32)
