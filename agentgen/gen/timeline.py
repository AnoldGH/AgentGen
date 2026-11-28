"""Timeline placement: client rate skew, renewal session arrivals, rate(t).

Design doc Sec. 4, stages 1 and 4:

* ``fit_rate_profile`` estimates the aggregate session-start intensity rate(t)
  as a piecewise-constant density over fixed bins (default 1 h), smoothed with a
  small moving average. Train and test splits are by user over the same calendar
  window, so the profile is reused on the same time axis.
* ``fit_pareto_alpha`` gives the MLE (Hill) tail index of per-user session counts.
  Client base rates are Pareto draws, scaled per archetype by that archetype's
  median sessions/user.
* ``client_session_starts`` turns one client's session count into start times:
  m Gamma(1/cv^2) inter-arrivals in *operational time* (renewal process
  conditioned on m events), then mapped to wall clock through the inverse
  cumulative rate(t). CV > 1 produces the bursty, clustered usage of a single
  developer; CV = 1 is Poisson.
* ``poisson_starts`` is the homogeneous baseline used by G1-G3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def poisson_starts(n: int, duration_s: float, rng: np.random.Generator, t0: float = 0.0):
    return t0 + np.sort(rng.uniform(0.0, duration_s, n))


def fit_rate_profile(session_starts: np.ndarray, t0: float, duration_s: float,
                     bin_s: float = 3600.0, smooth_bins: int = 3) -> dict:
    nb = max(1, int(np.ceil(duration_s / bin_s)))
    h, _ = np.histogram(np.asarray(session_starts) - t0, bins=nb, range=(0, nb * bin_s))
    h = h.astype(float)
    if smooth_bins > 1:
        k = np.ones(smooth_bins) / smooth_bins
        h = np.convolve(h, k, mode="same")
    h += 1e-9
    return {"bin_s": float(bin_s), "t0": float(t0), "density": (h / h.sum()).tolist()}


def warp(u: np.ndarray, profile: dict | None, duration_s: float, t0: float = 0.0) -> np.ndarray:
    """Map operational time u in [0,1] to wall-clock time via the inverse cumulative rate."""
    u = np.clip(np.asarray(u, dtype=float), 0, 1)
    if profile is None:
        return t0 + u * duration_s
    dens = np.asarray(profile["density"])
    edges = np.arange(len(dens) + 1) * profile["bin_s"]
    cdf = np.concatenate([[0.0], np.cumsum(dens)])
    t = np.interp(u, cdf, edges)
    return t0 + np.minimum(t, duration_s)


def fit_pareto_alpha(counts) -> float:
    """Hill/MLE tail index for counts >= 1 with x_min = min(counts)."""
    x = np.asarray(pd.Series(counts).dropna(), dtype=float)
    x = x[x >= 1]
    if len(x) < 3:
        return 1.5
    xmin = x.min()
    s = np.log(x / xmin).sum()
    return float(np.clip(len(x) / s, 0.3, 10.0)) if s > 0 else 10.0


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 2 or x.sum() <= 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def fit_pareto_alpha_gini(counts, scale=None, grid=None, n_rep: int = 400, seed: int = 0) -> dict:
    """Pick the Pareto tail index whose client shares match the empirical Gini.

    The Hill MLE on per-user session counts (x_min = 1) is dominated by the many
    1-2 session users and returns alpha < 1 (infinite mean) on small populations,
    which lets one synthetic client absorb almost every session. Matching the
    Gini of the realised per-client session counts over a grid (same n_clients,
    same archetype scaling, multinomial noise included) targets the quantity we
    care about, namely concentration. Returns alpha, target and fitted Gini, and
    the Hill value for the record.
    """
    c = np.asarray(counts, dtype=float)
    n, N = len(c), int(c.sum())
    target = gini(c)
    grid = np.round(np.arange(0.6, 6.01, 0.1), 2) if grid is None else grid
    rng = np.random.default_rng(seed)
    best = None
    for a in grid:
        gs = []
        for _ in range(max(20, n_rep // 10)):
            sh = pareto_rates(n, a, rng, scale)
            gs.append(gini(rng.multinomial(N, sh)))
        g = float(np.mean(gs))
        if best is None or abs(g - target) < abs(best[1] - target):
            best = (float(a), g)
    return {"alpha": best[0], "gini_target": target, "gini_fit": best[1],
            "alpha_hill": fit_pareto_alpha(c), "method": "Gini matching over grid 0.6..6.0"}


def fit_interarrival_cv(df_sessions: pd.DataFrame) -> float:
    """Pooled CV of a client's consecutive session-start gaps (needs client_id, t_start)."""
    cvs = []
    for _, g in df_sessions.groupby("client_id"):
        t = np.sort(g["t_start"].to_numpy())
        if len(t) >= 4:
            gaps = np.diff(t)
            if gaps.mean() > 0:
                cvs.append(gaps.std() / gaps.mean())
    return float(np.clip(np.median(cvs), 0.5, 5.0)) if cvs else 1.0


def pareto_rates(n_clients: int, alpha: float, rng: np.random.Generator,
                 scale: np.ndarray | None = None) -> np.ndarray:
    r = rng.pareto(alpha, n_clients) + 1.0
    if scale is not None:
        r = r * np.asarray(scale, dtype=float)
    return r / r.sum()


def allocate_sessions(n_sessions: int, shares: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Session count per client ~ Multinomial(n_sessions, shares)."""
    return rng.multinomial(n_sessions, shares)


def client_session_starts(m: int, cv: float, rng: np.random.Generator, profile: dict | None,
                          duration_s: float, t0: float = 0.0) -> np.ndarray:
    if m <= 0:
        return np.empty(0)
    shape = 1.0 / max(cv, 1e-3) ** 2
    g = rng.gamma(shape, 1.0, m + 1)
    u = np.cumsum(g)[:-1] / g.sum()
    return warp(u, profile, duration_s, t0)
