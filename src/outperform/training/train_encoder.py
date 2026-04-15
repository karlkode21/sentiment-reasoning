from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from outperform.utils.io import read_parquet
from outperform.utils.seeds import set_global_seed
from outperform.utils.logging import JsonlLogger
from outperform.eval.classification import compute_metrics

LABEL2ID = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class EncoderDataset(Dataset):
    def __init__(self, df, tok, max_len: int):
        self.df = df.reset_index(drop=True)
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        enc = self.tok(
            str(row["statement"]),
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "label": LABEL2ID[row["label"]],
        }


def _collate(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
    }


@torch.no_grad()
def evaluate_enc(model, loader, device):
    model.eval()
    preds, golds = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).logits
        p = logits.argmax(-1).cpu().numpy().tolist()
        preds.extend(ID2LABEL[i] for i in p)
        golds.extend(ID2LABEL[g.item()] for g in batch["labels"])
    return compute_metrics(golds, preds), preds, golds


def train(cfg: dict) -> dict:
    set_global_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_dir / "train.jsonl")
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["name"],
        num_labels=cfg["model"]["num_labels"],
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_df = read_parquet(cfg["data"]["train_parquet"])
    dev_df = read_parquet(cfg["data"]["dev_parquet"])
    test_df = read_parquet(cfg["data"]["test_parquet"])

    make = lambda df: EncoderDataset(df, tok, cfg["training"]["max_seq_len"])
    train_loader = DataLoader(
        make(train_df),
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        collate_fn=_collate,
    )
    dev_loader = DataLoader(
        make(dev_df),
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=_collate,
    )
    test_loader = DataLoader(
        make(test_df),
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=_collate,
    )

    num_steps = cfg["training"]["epochs"] * len(train_loader)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"])
    sched = get_linear_schedule_with_warmup(
        optim,
        int(num_steps * cfg["training"]["warmup_ratio"]),
        num_steps,
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1 = -1.0
    bad_epochs = 0
    step = 0
    total_epochs = cfg["training"]["epochs"]
    for epoch in range(total_epochs):
        model.train()
        pbar = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{total_epochs}",
            leave=False,
        )
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            loss = loss_fn(logits, batch["labels"])
            loss.backward()
            optim.step()
            sched.step()
            optim.zero_grad()
            step += 1
            loss_val = float(loss.item())
            logger.write({"step": step, "train_loss": loss_val})
            writer.add_scalar("train/loss", loss_val, step)
            writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
            pbar.set_postfix(loss=f"{loss_val:.4f}")
        metrics, _, _ = evaluate_enc(model, dev_loader, device)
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

    test_metrics, preds, golds = evaluate_enc(model, test_loader, device)
    logger.write({"split": "test", **test_metrics})
    for k, v in test_metrics.items():
        writer.add_scalar(f"test/{k}", v, 0)
    writer.flush()
    writer.close()
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

    import pandas as pd
    preds_df = pd.DataFrame({
        "statement": test_df["statement"].tolist(),
        "gold_label": golds,
        "predicted_label": preds,
        "predicted_rationale": [""] * len(preds),
        "entities": test_df["entities"].tolist() if "entities" in test_df.columns else [[]] * len(preds),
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
