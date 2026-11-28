"""Active sessions over time."""
from __future__ import annotations

import numpy as np
import pandas as pd


def active_sessions(df: pd.DataFrame, step_s: float = 60.0, time_col: str = "t_abs",
                    end_col: str | None = "latency_s", idle_timeout_s: float | None = None) -> pd.DataFrame:
    """Number of sessions active at each grid time.

    A session is active from its first request start to its last request end (start + latency_s if
    available). With `idle_timeout_s`, a session is split into activity spells wherever the gap between
    consecutive requests exceeds the timeout (so a session idle overnight does not count as active).
    Returns DataFrame [t, active].
    """
    d = df[["session_id", "req_idx", time_col] + ([end_col] if end_col and end_col in df else [])].dropna(subset=[time_col])
    d = d.sort_values(["session_id", time_col])
    start = d[time_col].to_numpy(float)
    end = start + (d[end_col].fillna(0).clip(lower=0).to_numpy(float) if end_col and end_col in d else 0)
    sid = d["session_id"].to_numpy()
    new = np.ones(len(d), bool)
    new[1:] = sid[1:] != sid[:-1]
    if idle_timeout_s is not None:
        pe = pd.Series(end).groupby(pd.Series(sid)).cummax().shift(1).to_numpy()
        new |= (start - np.nan_to_num(pe, nan=-np.inf)) > idle_timeout_s
    spell = np.cumsum(new)
    g = pd.DataFrame({"s": spell, "a": start, "b": end}).groupby("s").agg(a=("a", "min"), b=("b", "max"))
    grid = np.arange(np.floor(start.min()), end.max() + step_s, step_s)
    a = np.sort(g.a.to_numpy())
    b = np.sort(g.b.to_numpy())
    act = np.searchsorted(a, grid, side="right") - np.searchsorted(b, grid, side="left")
    return pd.DataFrame({"t": grid, "active": act})
