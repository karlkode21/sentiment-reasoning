"""Compute ROUGE + BERTScore across all runs with rationale generations."""
from pathlib import Path
import pandas as pd

from outperform.eval.rationale_auto import rouge_bertscore
from outperform.eval.classification import compute_metrics


def main():
    rows = []
    for p in sorted(Path("outputs").glob("*/test_predictions.parquet")):
        run = p.parent.name
        df = pd.read_parquet(p)
        cls = compute_metrics(df["gold_label"].tolist(), df["predicted_label"].tolist())
        has_rationale = (df["predicted_rationale"].astype(str).str.strip() != "").any()
        if has_rationale:
            ratn = rouge_bertscore(df["rationale"].tolist() if "rationale" in df.columns else [""] * len(df),
                                    df["predicted_rationale"].tolist())
        else:
            ratn = {}
        rows.append({"run": run, **cls, **ratn})
        print(run, cls, ratn)
    pd.DataFrame(rows).to_csv("results/all_automatic.csv", index=False)


if __name__ == "__main__":
    main()
