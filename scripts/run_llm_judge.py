"""Phase H: LLM-judge faithfulness evaluation via OpenRouter.

Prerequisites:
1. `results/calibration_authors.csv` — 50 hand-rated examples with columns
   statement, predicted_label, predicted_rationale, transcript_faithfulness,
   label_support, clinical_plausibility
2. `OPENROUTER_API_KEY` set in .env
"""
from pathlib import Path
import pandas as pd

from outperform.eval.llm_judge import judge_rationales, calibration_spearman
from outperform.utils.openrouter import make_client
from outperform.utils.io import read_parquet


def stratified_sample(df: pd.DataFrame, n: int = 300, seed: int = 42) -> pd.DataFrame:
    grouped = df.groupby("gold_label", group_keys=False)
    return grouped.apply(
        lambda g: g.sample(n=max(int(n * len(g) / len(df)), 1), random_state=seed)
    ).reset_index(drop=True)


def main():
    calib_path = Path("results/calibration_authors.csv")
    if not calib_path.exists():
        raise SystemExit(
            "Missing results/calibration_authors.csv. Create it by hand-rating "
            "50 examples with the JUDGE_PROMPT rubric before running."
        )
    calib = pd.read_csv(calib_path)
    client = make_client()
    judge = judge_rationales(calib, client=client, log_path=Path("logs/judge_calibration.jsonl"))
    rho = calibration_spearman(calib, judge)
    print(f"calibration Spearman rho = {rho:.3f}")
    Path("results/calibration_rho.txt").write_text(f"{rho:.3f}\n")
    if rho < 0.6:
        raise SystemExit("calibration failed (rho < 0.6); aborting LLM-judge tier per spec")

    for p in sorted(Path("outputs").glob("*/test_predictions.parquet")):
        run = p.parent.name
        out_path = Path(f"results/judge_{run}.csv")
        if out_path.exists():
            print(f"SKIP {run}")
            continue
        preds = read_parquet(p)
        if (preds["predicted_rationale"].astype(str).str.strip() == "").all():
            continue  # encoder runs have no rationale
        sample = stratified_sample(preds, n=300)
        scored = judge_rationales(sample, client=client, log_path=Path(f"logs/judge_{run}.jsonl"))
        merged = pd.concat([sample.reset_index(drop=True), scored], axis=1)
        merged.to_csv(out_path, index=False)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
