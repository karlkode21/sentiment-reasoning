"""Aggregate all results CSVs into final paper-ready tables."""
from pathlib import Path
import pandas as pd


def _safe_read(p: str | Path) -> pd.DataFrame:
    p = Path(p)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def main():
    Path("results").mkdir(exist_ok=True)

    all_runs = _safe_read("results/all_runs.csv")
    auto = _safe_read("results/all_automatic.csv")
    sig = _safe_read("results/significance.csv")
    perturb = _safe_read("results/perturb_summary.csv")
    xling = _safe_read("results/crosslingual_results.csv")

    # Main headline table: reproduction + modern + method/matched/scale rows
    main_prefixes = ("repro_", "modern_", "c1_", "c6_", "matched_", "scale_")
    if not all_runs.empty:
        main = all_runs[all_runs["run"].str.startswith(main_prefixes)]
        main.to_csv("results/table_main.csv", index=False)

    # Ablation table
    if not all_runs.empty:
        abl = all_runs[all_runs["run"].str.startswith(("c1_", "c2_", "c3_", "c4_", "c5_", "c6_"))]
        abl.to_csv("results/table_ablation.csv", index=False)

    # Rationale quality table
    if not auto.empty:
        cols = [c for c in ("run", "rouge1", "rouge2", "rougeL", "rougeLsum", "bertscore_f1") if c in auto.columns]
        auto[cols].to_csv("results/table_rationale_quality.csv", index=False)

    if not sig.empty:
        sig.to_csv("results/table_significance.csv", index=False)
    if not xling.empty:
        xling.to_csv("results/table_crosslingual.csv", index=False)
    if not perturb.empty:
        perturb.to_csv("results/table_perturb.csv", index=False)

    print("Built tables in results/table_*.csv")


if __name__ == "__main__":
    main()
