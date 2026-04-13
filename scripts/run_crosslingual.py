"""Phase I: zero-shot cross-lingual evaluation of the best SCoRD+CEGR model."""
from pathlib import Path
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from outperform.eval.classification import compute_metrics
from outperform.eval.rationale_auto import rouge_bertscore
from outperform.training.train_decoder import _parse_label
from outperform.utils.prompts import format_student

BASE = "Qwen/Qwen2.5-7B-Instruct"
BEST_RUN = "outputs/c6_s42/best"
LANGS = ("french", "german", "chinese", "vietnamese")


@torch.no_grad()
def _infer(model, tok, df: pd.DataFrame) -> pd.DataFrame:
    device = next(model.parameters()).device
    preds, rats = [], []
    for _, row in df.iterrows():
        prompt = format_student(
            statement=row["statement"],
            entities=row.get("entities", []),
            cegr=bool(row.get("entities")),
        ) + "\nAnswer: "
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
        out = model.generate(**inp, max_new_tokens=80, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        preds.append(_parse_label(text))
        rats.append(text)
    return pd.DataFrame({"predicted_label": preds, "predicted_rationale": rats})


def main():
    if not Path(BEST_RUN).exists():
        raise SystemExit(f"missing {BEST_RUN} — run ablation C6 first")

    tok = AutoTokenizer.from_pretrained(BEST_RUN)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, BEST_RUN)
    model.eval()

    rows = []
    for lang in LANGS:
        path = Path(f"data/crosslingual/{lang}_test.parquet")
        if not path.exists():
            print(f"[warn] missing {path}; skipping")
            continue
        df = pd.read_parquet(path)
        out = _infer(model, tok, df)
        cls = compute_metrics(df["label"].tolist(), out["predicted_label"].tolist())
        try:
            ratn = rouge_bertscore(df["rationale"].tolist(), out["predicted_rationale"].tolist())
        except Exception as e:
            print(f"[warn] rationale eval skipped for {lang}: {e}")
            ratn = {}
        rows.append({"language": lang, **cls, **ratn})
        print(lang, cls, ratn)
    pd.DataFrame(rows).to_csv("results/crosslingual_results.csv", index=False)


if __name__ == "__main__":
    main()
