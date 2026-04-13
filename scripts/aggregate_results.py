"""Aggregate test_metrics.json files across all runs in outputs/."""
import json
from pathlib import Path
import pandas as pd


def main():
    rows = []
    for p in sorted(Path("outputs").glob("*/test_metrics.json")):
        try:
            m = json.loads(p.read_text())
        except Exception:
            continue
        rows.append({"run": p.parent.name, **m})
    if not rows:
        print("no runs found")
        return
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/all_runs.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
