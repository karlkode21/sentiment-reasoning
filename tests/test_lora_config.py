from outperform.training.lora_config import build_lora_config


def test_build_lora_config_default_targets():
    cfg = build_lora_config(r=16)
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert set(cfg.target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj"}
