from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import get_peft_model

from outperform.utils.io import read_parquet
from outperform.utils.seeds import set_global_seed
from outperform.utils.logging import JsonlLogger
from outperform.training.dataset import SentimentReasoningDataset
from outperform.training.collator import CausalLMCollator
from outperform.training.lora_config import build_lora_config
from outperform.training.loss import weighted_causal_lm_loss, grounding_reward
from outperform.eval.classification import compute_metrics


def _parse_label(text: str) -> str:
    """Pick the label that appears first in the generated text.

    Two safeguards:
      - only consider the first line (prevents hallucinated continuations from
        voting after the real answer),
      - rank by character position, not fixed order — so an initial "NEUTRAL"
        is not overridden by a later "POSITIVE" in the same line.
    """
    if not text:
        return "NEUTRAL"
    first_line = text.upper().split("\n", 1)[0]
    hits = {}
    for tok in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
        i = first_line.find(tok)
        if i >= 0:
            hits[tok] = i
    if hits:
        return min(hits, key=hits.get)
    # Fallback: scan the whole text
    up = text.upper()
    hits = {}
    for tok in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
        i = up.find(tok)
        if i >= 0:
            hits[tok] = i
    if hits:
        return min(hits, key=hits.get)
    return "NEUTRAL"


@torch.no_grad()
def evaluate(model, tokenizer, loader, device, max_new: int = 80):
    model.eval()
    preds: list[str] = []
    golds: list[str] = []
    gen_texts: list[str] = []
    entities_out: list[list[dict]] = []
    for batch in loader:
        prompts = batch["prompts"]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        decoded = tokenizer.batch_decode(
            out[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        preds.extend(_parse_label(d) for d in decoded)
        gen_texts.extend(decoded)
        golds.extend(batch["gold_labels"])
        entities_out.extend(batch["entities"])
    metrics = compute_metrics(golds, preds)
    return metrics, gen_texts, preds, golds, entities_out


def train(cfg: dict) -> dict:
    set_global_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_dir / "train.jsonl")
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    lora_cfg = build_lora_config(r=cfg["training"]["lora_rank"])
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_df = read_parquet(cfg["data"]["train_parquet"])
    dev_df = read_parquet(cfg["data"]["dev_parquet"])
    test_df = read_parquet(cfg["data"]["test_parquet"])

    cegr = cfg["data"].get("cegr", False)
    use_scord = cfg["data"].get("use_scord", False)
    label_only = cfg["data"].get("label_only", False)
    lambda_ground = cfg["training"].get("lambda_ground", 0.0)

    train_ds = SentimentReasoningDataset(
        train_df, cegr=cegr, use_scord=use_scord, label_only=label_only, seed=cfg["seed"]
    )
    dev_ds = SentimentReasoningDataset(
        dev_df, cegr=cegr, use_scord=False, label_only=label_only, seed=cfg["seed"]
    )
    test_ds = SentimentReasoningDataset(
        test_df, cegr=cegr, use_scord=False, label_only=label_only, seed=cfg["seed"]
    )

    collate = CausalLMCollator(tokenizer=tok, max_len=cfg["training"]["max_seq_len"])
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        collate_fn=collate,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=collate,
    )

    grad_accum = cfg["training"]["grad_accum"]
    num_update_steps = cfg["training"]["epochs"] * max(len(train_loader) // grad_accum, 1)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["training"]["lr"],
    )
    sched = get_linear_schedule_with_warmup(
        optim,
        int(num_update_steps * cfg["training"]["warmup_ratio"]),
        num_update_steps,
    )

    best_f1 = -1.0
    bad_epochs = 0
    step = 0
    total_epochs = cfg["training"]["epochs"]
    for epoch in range(total_epochs):
        model.train()
        optim.zero_grad()
        pbar = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{total_epochs}",
            leave=False,
        )
        for i, batch in enumerate(pbar):
            dev_batch = {
                k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
            }
            out = model(
                input_ids=dev_batch["input_ids"],
                attention_mask=dev_batch["attention_mask"],
            )
            loss = weighted_causal_lm_loss(
                out.logits, dev_batch["labels"], dev_batch["weights"]
            )
            if lambda_ground > 0:
                with torch.no_grad():
                    gen = model.generate(
                        input_ids=dev_batch["input_ids"],
                        attention_mask=dev_batch["attention_mask"],
                        max_new_tokens=40,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                    )
                    gen_text = tok.batch_decode(
                        gen[:, dev_batch["input_ids"].shape[1] :],
                        skip_special_tokens=True,
                    )
                reward = grounding_reward(gen_text, batch["entities"]).to(loss.device)
                loss = loss - lambda_ground * reward.mean()

            (loss / grad_accum).backward()
            if (i + 1) % grad_accum == 0:
                optim.step()
                sched.step()
                optim.zero_grad()
                step += 1
                loss_val = float(loss.item())
                logger.write({"step": step, "train_loss": loss_val})
                writer.add_scalar("train/loss", loss_val, step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
                pbar.set_postfix(loss=f"{loss_val:.4f}")

        metrics, _, _, _, _ = evaluate(
            model, tok, dev_loader, device, max_new=cfg["eval"]["generate_max_new"]
        )
        logger.write({"epoch": epoch, "split": "dev", **metrics})
        for k, v in metrics.items():
            writer.add_scalar(f"dev/{k}", v, epoch)
        print(f"[epoch {epoch + 1}/{total_epochs}] dev {metrics}")
        if metrics["macro_f1"] > best_f1 + 1e-6:
            best_f1 = metrics["macro_f1"]
            bad_epochs = 0
            model.save_pretrained(out_dir / "best")
            tok.save_pretrained(out_dir / "best")
        else:
            bad_epochs += 1
            if bad_epochs > cfg["training"]["early_stopping_patience"]:
                break

    test_metrics, gen_texts, preds, golds, entities_out = evaluate(
        model, tok, test_loader, device, max_new=cfg["eval"]["generate_max_new"]
    )
    logger.write({"split": "test", **test_metrics})
    for k, v in test_metrics.items():
        writer.add_scalar(f"test/{k}", v, 0)
    writer.flush()
    writer.close()
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

    # Save predictions for downstream eval
    import pandas as pd
    preds_df = pd.DataFrame({
        "statement": [test_ds.df.iloc[i]["statement"] for i in range(len(test_ds))],
        "gold_label": golds,
        "predicted_label": preds,
        "predicted_rationale": gen_texts,
        "entities": entities_out,
    })
    preds_df.to_parquet(out_dir / "test_predictions.parquet", index=False)

    return test_metrics


def _apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for ov in overrides:
        key, value = ov.split("=", 1)
        ref = cfg
        keys = key.split(".")
        for k in keys[:-1]:
            ref = ref.setdefault(k, {})
        ref[keys[-1]] = yaml.safe_load(value)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg = _apply_overrides(cfg, args.override)
    train(cfg)


if __name__ == "__main__":
    main()
