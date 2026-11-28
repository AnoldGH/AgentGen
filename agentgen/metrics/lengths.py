"""Length metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def lag1_autocorr(df: pd.DataFrame, col: str = "in_tokens", min_len: int = 3, pooled: bool = True):
    """Lag-1 autocorrelation of `col` within sessions (req_idx order).

    pooled=True: Pearson r over all (x_k, x_{k+1}) pairs pooled across sessions, after centering each
    session by its own mean (so between-session level differences do not inflate r).
    pooled=False: per-session r (sessions with >= min_len requests), returned as a Series.
    """
    d = df.sort_values(["session_id", "req_idx"])[["session_id", col]].dropna()
    n = d.groupby("session_id")[col].transform("size")
    d = d[n >= min_len]
    x = d[col].astype(float) - d.groupby("session_id")[col].transform("mean")
    nxt = x.groupby(d["session_id"]).shift(-1)
    if pooled:
        m = nxt.notna()
        a, b = x[m].to_numpy(), nxt[m].to_numpy()
        return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else np.nan
    out = {}
    for s, g in d.groupby("session_id"):
        v = g[col].to_numpy(float)
        out[s] = np.corrcoef(v[:-1], v[1:])[0, 1] if v[:-1].std() > 0 and v[1:].std() > 0 else np.nan
    return pd.Series(out, name="lag1")
