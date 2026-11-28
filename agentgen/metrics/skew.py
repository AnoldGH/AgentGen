"""Skew across entities (sessions, users): Lorenz curve and top-k% share."""
from __future__ import annotations

import numpy as np


def lorenz(values):
    """Return (x, y): fraction of entities (ascending by value) vs cumulative fraction of total."""
    v = np.sort(np.asarray(values, dtype=float))
    v = v[~np.isnan(v)]
    y = np.concatenate([[0], np.cumsum(v)]) / v.sum()
    x = np.linspace(0, 1, len(v) + 1)
    return x, y


def top_share(values, frac: float = 0.05) -> float:
    """Share of the total held by the top `frac` of entities (at least one entity)."""
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    v = v[~np.isnan(v)]
    k = max(1, int(np.ceil(frac * len(v))))
    return float(v[:k].sum() / v.sum())


def gini(values) -> float:
    x, y = lorenz(values)
    return float(1 - 2 * np.trapz(y, x))
