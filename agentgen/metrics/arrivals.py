"""Arrival-process metrics: per-window rate / CV of inter-arrivals / IDC; Gamma vs Weibull fit (ServeGen style)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def window_stats(t, window_s: float = 600.0, min_arrivals: int = 3) -> pd.DataFrame:
    """Per fixed window of `window_s` seconds: n, rate (req/s), mean/CV of inter-arrival times.

    t: arrival times (s). Inter-arrivals are taken between consecutive arrivals inside a window.
    """
    t = np.sort(np.asarray(t, dtype=float))
    t = t[~np.isnan(t)]
    if len(t) == 0:
        return pd.DataFrame(columns=["window_start", "n", "rate", "iat_mean", "iat_cv"])
    w = np.floor((t - t[0]) / window_s).astype(np.int64)
    rows = []
    for k in range(w.max() + 1):
        x = t[w == k]
        iat = np.diff(x)
        cv = iat.std() / iat.mean() if len(x) >= min_arrivals and iat.mean() > 0 else np.nan
        rows.append((t[0] + k * window_s, len(x), len(x) / window_s, iat.mean() if len(iat) else np.nan, cv))
    return pd.DataFrame(rows, columns=["window_start", "n", "rate", "iat_mean", "iat_cv"])


def idc(t, bin_s: float = 1.0) -> float:
    """Index of dispersion for counts: Var(N)/E(N) of arrivals per `bin_s` bin (1 for Poisson)."""
    t = np.asarray(t, dtype=float)
    t = t[~np.isnan(t)]
    if len(t) < 2:
        return np.nan
    edges = np.arange(t.min(), t.max() + bin_s, bin_s)
    c = np.histogram(t, bins=edges)[0] if len(edges) > 1 else np.array([len(t)])
    return float(c.var() / c.mean()) if c.mean() > 0 else np.nan


def fit_interarrival(iat) -> dict:
    """MLE Gamma and Weibull (loc=0) fits to positive inter-arrival times; pick the lower KS statistic."""
    x = np.asarray(iat, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    out = {"n": len(x)}
    if len(x) < 5:
        return {**out, "best": None}
    for name, dist in (("gamma", stats.gamma), ("weibull", stats.weibull_min)):
        p = dist.fit(x, floc=0)
        ks = stats.kstest(x, dist.cdf, args=p)
        out[name] = {"shape": p[0], "scale": p[2], "ks": ks.statistic, "p": ks.pvalue}
    out["best"] = min(("gamma", "weibull"), key=lambda k: out[k]["ks"])
    return out
