"""Paired bootstrap CI and McNemar exact test (proposal section 8; milestone M12). Stdlib + numpy."""
from __future__ import annotations

from math import comb
from typing import Sequence, Tuple

import numpy as np


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000, seed: int = 42,
                        alpha: float = 0.05) -> Tuple[float, float, float]:
    """Mean paired difference (a - b) and its (1-alpha) percentile bootstrap CI, resampling TASKS."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.mean()), float(lo), float(hi)


def mcnemar_exact(a_correct: Sequence[int], b_correct: Sequence[int]) -> Tuple[int, int, float]:
    """Exact two-sided McNemar on paired correctness. Returns (b01, b10, p) where b10 = a right & b wrong."""
    a, b = np.asarray(a_correct, int), np.asarray(b_correct, int)
    b10 = int(((a == 1) & (b == 0)).sum())
    b01 = int(((a == 0) & (b == 1)).sum())
    n = b10 + b01
    if n == 0:
        return b01, b10, 1.0
    k = min(b10, b01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return b01, b10, p
