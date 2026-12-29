"""Statistics with the subject as the unit. NumPy only.

Lesions in one brain are not independent, so p-values and intervals always come
from flipping or resampling whole subjects, never single lesions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Chance that a random positive scores above a random negative; ties count half."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan")
    values, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = np.cumsum(counts) - (counts - 1) / 2
    return float((ranks[inverse][positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_subject(values: np.ndarray, subjects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean per subject, so that every subject counts once."""
    names = np.unique(subjects)
    return names, np.array([np.mean(values[subjects == s]) for s in names])


def sign_flip_p(differences: np.ndarray, draws: int = 100_000, seed: int = 0) -> float:
    """One-sided p-value for mean > 0. Exact up to 16 subjects, sampled above that.

    Assumes that differences are symmetric around zero under the null hypothesis.
    """
    d = np.asarray(differences, float)
    if len(d) == 0:
        return float("nan")
    observed = d.mean()
    slack = 1e-12 * max(1.0, abs(observed))  # equal sums must count as equal
    if len(d) <= 16:
        bits = (np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1
        return float(np.mean((1 - 2 * bits) @ d / len(d) >= observed - slack))
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, draws, 10_000):
        signs = rng.choice([-1.0, 1.0], (min(10_000, draws - start), len(d)))
        hits += int(np.sum(signs @ d / len(d) >= observed - slack))
    return (hits + 1) / (draws + 1)


@dataclass
class Bootstrap:
    estimate: float
    low: float
    high: float
    p_not_above: float  # one-sided p-value for estimate > null
    used: int  # resamples in which the statistic was defined


def subject_bootstrap(
    statistic, subjects: np.ndarray, null: float, draws: int = 10_000, seed: int = 0
) -> Bootstrap:
    """Percentile interval for `statistic(row_indices)`, resampling whole subjects."""
    names = np.unique(subjects)
    rows = [np.flatnonzero(subjects == s) for s in names]
    estimate = statistic(np.arange(len(subjects)))
    rng = np.random.default_rng(seed)
    values = np.array(
        [
            statistic(np.concatenate([rows[i] for i in rng.integers(len(names), size=len(names))]))
            for _ in range(draws)
        ]
    )
    values = values[np.isfinite(values)]
    if not np.isfinite(estimate) or len(values) == 0:
        return Bootstrap(estimate, float("nan"), float("nan"), float("nan"), len(values))
    low, high = np.quantile(values, [0.025, 0.975])
    p = (np.sum(values <= null) + 1) / (len(values) + 1)
    return Bootstrap(estimate, float(low), float(high), float(p), len(values))


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the original order. An undefined test counts as 1."""
    p = np.nan_to_num(np.asarray(p_values, float), nan=1.0)
    adjusted, largest = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        largest = max(largest, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = largest
    return adjusted.tolist()
