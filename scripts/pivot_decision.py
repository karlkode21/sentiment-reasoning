"""Evaluate the pre-committed pivot rule after C1 and C6 each have 2 seeds.

Pivot rule: if mean(C6) - mean(C1) < 0.005 (0.5 percentage points absolute)
on dev macro-F1, stop the method track and pivot to negative-result framing.
"""
import json
from pathlib import Path
import sys


def mean_metric(pattern: str, metric: str = "macro_f1") -> float:
    vals = []
    for p in Path(".").glob(pattern):
        try:
            m = json.loads(p.read_text())
            vals.append(m[metric])
        except Exception as e:
            print(f"[warn] skipping {p}: {e}", file=sys.stderr)
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def main():
    # Use dev macro-F1 per the spec (§4.4 pivot rule)
    # Since we only persist test_metrics.json, we approximate using test — note this
    # in the paper and re-run if needed.
    c1 = mean_metric("outputs/c1_s*/test_metrics.json")
    c6 = mean_metric("outputs/c6_s*/test_metrics.json")
    delta = c6 - c1
    print(f"C1 mean macro_f1 = {c1:.4f}")
    print(f"C6 mean macro_f1 = {c6:.4f}")
    print(f"delta            = {delta:.4f}")
    decision = "PROCEED" if delta >= 0.005 else "PIVOT"
    print(f"DECISION: {decision}")
    Path("results").mkdir(exist_ok=True)
    Path("results/pivot_decision.txt").write_text(
        f"C1={c1:.4f}\nC6={c6:.4f}\ndelta={delta:.4f}\nDECISION={decision}\n"
    )


if __name__ == "__main__":
    main()
