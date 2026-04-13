"""Paired bootstrap significance: best SCoRD+CEGR run vs every baseline."""
from pathlib import Path
import pandas as pd

from outperform.eval.bootstrap import paired_bootstrap
from outperform.eval.classification import compute_metrics

BEST_RUN_PATTERN = "outputs/c6_s42/test_predictions.parquet"


def main():
    best_path = Path(BEST_RUN_PATTERN)
    if not best_path.exists():
        print(f"missing {BEST_RUN_PATTERN}; run ablation first")
        return
    best = pd.read_parquet(best_path)
    gold = best["gold_label"].tolist()
    best_pred = best["predicted_label"].tolist()

    rows = []
    for p in sorted(Path("outputs").glob("*/test_predictions.parquet")):
        if p == best_path:
            continue
        other = pd.read_parquet(p)
        if other["gold_label"].tolist() != gold:
            print(f"[warn] {p.parent.name} has different gold order; skipping")
            continue
        b_pred = other["predicted_label"].tolist()
        delta = compute_metrics(gold, best_pred)["macro_f1"] - compute_metrics(gold, b_pred)["macro_f1"]
        p_value = paired_bootstrap(gold, best_pred, b_pred, n_resamples=10_000, seed=42)
        rows.append({"baseline": p.parent.name, "delta_macro_f1": delta, "p_value": p_value})
        print(rows[-1])
    pd.DataFrame(rows).to_csv("results/significance.csv", index=False)


if __name__ == "__main__":
    main()
