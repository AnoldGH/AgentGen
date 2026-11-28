"""Session structure metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def gap_decomposition(df: pd.DataFrame, bins=(0, 1, 10, 60, 300, 1800, 3600, np.inf)) -> pd.DataFrame:
    """Idle-gap (gap_before_s) distribution split by `kind`: count, quantiles, total idle seconds,
    and share of requests per gap bin. Negative gaps are clipped to 0."""
    d = df[["kind", "gap_before_s"]].dropna()
    d = d.assign(g=d.gap_before_s.clip(lower=0))
    q = d.groupby("kind").g.describe(percentiles=[.1, .5, .9, .99])
    q["total_idle_s"] = d.groupby("kind").g.sum()
    q["idle_share"] = q.total_idle_s / q.total_idle_s.sum()
    cut = pd.cut(d.g, bins=list(bins), right=False)
    share = pd.crosstab(d.kind, cut, normalize="index")
    share.columns = [f"share[{c}]" for c in share.columns]
    return q.join(share)
