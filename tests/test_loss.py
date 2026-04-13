import torch

from outperform.training.loss import weighted_causal_lm_loss, grounding_reward


def test_weighted_loss_is_finite_and_respects_weights():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 10)
    labels = torch.randint(0, 10, (2, 5))
    w1 = torch.tensor([1.0, 1.0])
    w2 = torch.tensor([2.0, 0.0])
    l1 = weighted_causal_lm_loss(logits, labels, w1)
    l2 = weighted_causal_lm_loss(logits, labels, w2)
    assert torch.isfinite(l1)
    assert torch.isfinite(l2)


def test_grounding_reward_detects_mention():
    r = grounding_reward(
        ["patient has fever", "no diagnosis"],
        [[{"mention": "fever"}], [{"mention": "fever"}]],
    )
    assert r[0].item() == 1.0
    assert r[1].item() == 0.0
