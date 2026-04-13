from __future__ import annotations
import numpy as np
from outperform.eval.classification import compute_metrics


def paired_bootstrap(
    gold: list[str],
    a_pred: list[str],
    b_pred: list[str],
    metric: str = "macro_f1",
    n_resamples: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided p-value under H0: a and b perform equally on `metric`."""
    gold_arr = np.array(gold)
    a = np.array(a_pred)
    b = np.array(b_pred)
    n = len(gold_arr)
    rng = np.random.default_rng(seed)
    observed = (
        compute_metrics(gold_arr.tolist(), a.tolist())[metric]
        - compute_metrics(gold_arr.tolist(), b.tolist())[metric]
    )
    diffs = np.empty(n_resamples)
    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        da = compute_metrics(gold_arr[idx].tolist(), a[idx].tolist())[metric]
        db = compute_metrics(gold_arr[idx].tolist(), b[idx].tolist())[metric]
        diffs[r] = da - db
    centered = diffs - diffs.mean()
    p = float((np.abs(centered) >= abs(observed)).mean())
    return p
