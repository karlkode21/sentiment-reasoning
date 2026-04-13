"""Phase H: causal-perturbation faithfulness.

For each trained model, re-run on (a) original, (b) masked-entities, (c) entity-only
inputs, then compute Faithfulness Rate and Sufficiency Rate.
"""
from pathlib import Path
import json
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from outperform.eval.causal_perturb import mask_cited_entities, entity_only_input, faithfulness_metrics
from outperform.training.train_decoder import _parse_label
from outperform.utils.prompts import format_student


def _load_model(run_dir: Path, base_model: str):
    tok = AutoTokenizer.from_pretrained(run_dir / "best")
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, str(run_dir / "best"))
    model.eval()
    return model, tok


@torch.no_grad()
def _predict(model, tok, statements: list[str], cegr: bool, entities_list: list[list[dict]]):
    device = next(model.parameters()).device
    preds = []
    for stmt, ents in zip(statements, entities_list):
        prompt = format_student(statement=stmt, entities=ents if cegr else None, cegr=cegr) + "\nAnswer: "
        inp = tok(prompt, return_tensors="pt").to(device)
        out = model.generate(**inp, max_new_tokens=20, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        preds.append(_parse_label(text))
    return preds


def evaluate_run(run_dir: Path, base_model: str, cegr: bool):
    preds_df = pd.read_parquet(run_dir / "test_predictions.parquet")
    model, tok = _load_model(run_dir, base_model)

    originals = preds_df["predicted_label"].tolist()
    statements = preds_df["statement"].tolist()
    rationales = preds_df["predicted_rationale"].tolist()
    entities_list = preds_df["entities"].tolist()

    masked_inputs = [mask_cited_entities(s, r, e) for s, r, e in zip(statements, rationales, entities_list)]
    entity_only = [entity_only_input(e) for e in entities_list]

    masked_preds = _predict(model, tok, masked_inputs, cegr=cegr, entities_list=entities_list)
    eo_preds = _predict(model, tok, entity_only, cegr=cegr, entities_list=entities_list)

    records = [
        {"original_pred": o, "masked_pred": m, "entity_only_pred": e}
        for o, m, e in zip(originals, masked_preds, eo_preds)
    ]
    return faithfulness_metrics(records)


def main():
    # Map run name prefix to (base_model, cegr flag)
    run_specs = {
        "c1": ("Qwen/Qwen2.5-7B-Instruct", False),
        "c2": ("Qwen/Qwen2.5-7B-Instruct", True),
        "c3": ("Qwen/Qwen2.5-7B-Instruct", True),
        "c4": ("Qwen/Qwen2.5-7B-Instruct", False),
        "c5": ("Qwen/Qwen2.5-7B-Instruct", True),
        "c6": ("Qwen/Qwen2.5-7B-Instruct", True),
        "matched_mistral7b_full": ("mistralai/Mistral-7B-v0.1", True),
        "scale_nemo12b_full": ("mistralai/Mistral-Nemo-Instruct-2407", True),
    }
    rows = []
    for run_dir in sorted(Path("outputs").glob("*/best")):
        name = run_dir.parent.name
        prefix = next((k for k in run_specs if name.startswith(k)), None)
        if prefix is None:
            continue
        base, cegr = run_specs[prefix]
        print(f"perturbing {name}")
        metrics = evaluate_run(run_dir.parent, base, cegr)
        rows.append({"run": name, **metrics})
    pd.DataFrame(rows).to_csv("results/perturb_summary.csv", index=False)


if __name__ == "__main__":
    main()
