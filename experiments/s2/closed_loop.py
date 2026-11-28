"""Toy discrete-event server: closed-loop agent replay vs open-loop replay.

Server.  `c` identical FIFO workers, which stand in for concurrent batch slots.
  service_i = slow * s0_i.  In the S2 experiments s0_i is the request's *recorded*
  latency (real traces; ServeGen requests draw i.i.d. from the same empirical
  latency distribution), so 1x reproduces the observed timing.  Fallback token model:
  s0_i = gamma + alpha * uncached_tokens_i + beta * out_tokens_i
with defaults alpha = 1e-4 s/token (10K tok/s prefill), beta = 0.02 s/token
(50 tok/s/stream decode), gamma = 0.05 s overhead.  `slow` is the load factor: a
slower model, a smaller GPU, or co-located load.  `c` is calibrated so that the
real trace's busiest hour has utilisation rho0 (default 0.7) at slow = 1.

Arrival disciplines
  closed  Agent semantics.  The first request of a session arrives at its recorded
          time, and request k+1 arrives at completion(k) + g_{k+1}.  g is the
          recorded think/tool gap: `gap_before_s` if the trace defines it as
          end-to-start (gap_mode="end_to_start"), else the recorded
          arrival-to-arrival time minus the baseline (slow = 1, no queueing)
          service time of request k, clipped at 0 (gap_mode="iat_minus_service").
  open    Timestamp replay, which is what a ServeGen-style trace drives (and also
          Mooncake-style replay of a real trace).  Arrivals are fixed whatever
          the server does.

Outputs per run: queueing delay (mean, p50, p99), time-averaged and peak
in-flight requests, session stretch (a session's span from first arrival to last
completion, divided by the same session's span at slow = 1), and the fraction of
requests issued *before their predecessor in the same session had completed*.
Such requests are impossible for a real agent, which waits for the response.

uncached tokens: cache_model="matched" (default) uses
  uncached_i = in_i * (1 - H_real),
the same token-weighted hit ratio for every workload.  This removes the cache
difference so that only the arrival discipline differs.  cache_model="sim" uses
per-request hits from the cache simulator (column `hit_tokens`).
"""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np
import pandas as pd

ALPHA, BETA, GAMMA = 1e-4, 0.02, 0.05


def service_time(df, alpha=ALPHA, beta=BETA, gamma=GAMMA):
    return gamma + alpha * df["uncached"].to_numpy(float) + beta * df["out_tokens"].to_numpy(float)


def fit_service(df: pd.DataFrame, min_rows: int = 100) -> dict:
    """Fit latency_s ~ gamma + alpha*uncached + beta*out_tokens by non-negative least
    squares on the real trace (needs `latency_s` and `hit_tokens`).  Then 1x
    service matches the recorded latencies on average, and open-loop replay of the
    real trace at 1x does not create artificial overlap.  Falls back to the defaults."""
    if "latency_s" not in df or df["latency_s"].notna().sum() < min_rows or "hit_tokens" not in df:
        return dict(alpha=ALPHA, beta=BETA, gamma=GAMMA, fitted=False)
    from scipy.optimize import nnls
    d = df[df["latency_s"].notna() & (df["latency_s"] > 0)]
    unc = (d["in_tokens"].astype(float) - d["hit_tokens"].astype(float)).clip(lower=0).to_numpy()
    X = np.column_stack([np.ones(len(d)), unc, d["out_tokens"].to_numpy(float)])
    y = d["latency_s"].to_numpy(float)
    # robust-ish: drop extreme latencies (tool stalls, retries) before fitting
    keep = y <= np.percentile(y, 99)
    coef, _ = nnls(X[keep], y[keep])
    return dict(gamma=float(coef[0]), alpha=float(coef[1]), beta=float(coef[2]), fitted=True,
                median_latency=float(np.median(y)))


def prepare(df: pd.DataFrame, cache_model="matched", hit_ratio=None, gap_mode="iat_minus_service",
            service=None, **svc) -> pd.DataFrame:
    """service: optional per-request 1x service times (aligned with df rows), used
    instead of the token model; e.g. the trace's recorded latency_s."""
    d = df.copy()
    if service is not None:
        d["s0"] = np.asarray(service, float)
    d = d.sort_values(["session_id", "t_abs"], kind="stable").reset_index(drop=True)
    if service is None:
        if cache_model == "matched":
            d["uncached"] = d["in_tokens"].astype(float) * (1 - float(hit_ratio))
        else:
            d["uncached"] = d["in_tokens"].astype(float) - d["hit_tokens"].astype(float)
        d["s0"] = service_time(d, **svc)
    same = d["session_id"].eq(d["session_id"].shift(1))
    g_iat = d["t_abs"].astype(float) - (d["t_abs"].shift(1).astype(float) + d["s0"].shift(1))
    if gap_mode == "end_to_start" and d["gap_before_s"].notna().any():
        g = d["gap_before_s"].astype(float).fillna(g_iat)
    else:
        g = g_iat
    d["gap"] = np.where(same, np.maximum(g.fillna(0).to_numpy(float), 0.0), np.nan)
    d["first"] = ~same
    return d


def calibrate_workers(d: pd.DataFrame, rho0=0.7, window=3600.0) -> int:
    """Smallest c such that utilisation in the busiest 1 h window is <= rho0 at slow=1,
    so the 1x baseline is stable even at the diurnal peak."""
    t = d["t_abs"].to_numpy(float)
    w = ((t - t.min()) // window).astype(int)
    peak = np.bincount(w, weights=d["s0"].to_numpy(float)).max()
    return max(int(np.ceil(peak / (rho0 * window))), 1)


def run(d: pd.DataFrame, mode: str, slow: float, c: int) -> dict:
    n = len(d)
    sess = d["session_id"].to_numpy()
    first = d["first"].to_numpy()
    gap = d["gap"].to_numpy(float)
    t_rec = d["t_abs"].to_numpy(float)
    svc = d["s0"].to_numpy(float) * slow
    nxt = np.full(n, -1)
    nxt[:-1] = np.where(sess[1:] == sess[:-1], np.arange(1, n), -1)

    arr = np.full(n, np.nan); start = np.full(n, np.nan); done = np.full(n, np.nan)
    ev: list = []  # (time, kind(0=dep,1=arr), idx)  departures first on ties
    if mode == "open":
        for i in range(n):
            ev.append((t_rec[i], 1, i))
        heapq.heapify(ev)
    else:
        for i in np.nonzero(first)[0]:
            heapq.heappush(ev, (t_rec[i], 1, int(i)))
    q = deque()
    free = c
    # in-flight integral
    last_t, inflight, area, peak = None, 0, 0.0, 0
    while ev:
        t, kind, i = heapq.heappop(ev)
        if last_t is not None:
            area += inflight * (t - last_t)
        last_t = t
        if kind == 1:
            arr[i] = t
            inflight += 1
            peak = max(peak, inflight)
            if free > 0:
                free -= 1; start[i] = t
                heapq.heappush(ev, (t + svc[i], 0, i))
            else:
                q.append(i)
        else:
            done[i] = t
            inflight -= 1
            if q:
                j = q.popleft(); start[j] = t
                heapq.heappush(ev, (t + svc[j], 0, j))
            else:
                free += 1
            if mode == "closed" and nxt[i] >= 0:
                j = nxt[i]
                heapq.heappush(ev, (t + gap[j], 1, int(j)))
    wait = start - arr
    span_t = (np.nanmax(done) - np.nanmin(arr)) if n else np.nan
    sd = pd.DataFrame({"s": sess, "a": arr, "d": done})
    g = sd.groupby("s")
    span = (g["d"].max() - g["a"].min())
    # requests issued before predecessor completed (impossible for an agent)
    prev_done = np.r_[np.nan, done[:-1]]
    has_prev = ~first
    viol = float(np.mean(arr[has_prev] < prev_done[has_prev] - 1e-6)) if has_prev.any() else np.nan
    return dict(mode=mode, slow=slow, c=c, n=n,
                wait_mean=float(np.nanmean(wait)), wait_p50=float(np.nanpercentile(wait, 50)),
                wait_p99=float(np.nanpercentile(wait, 99)),
                inflight_avg=float(area / span_t) if span_t > 0 else np.nan, inflight_peak=int(peak),
                makespan=float(span_t), _span=span, dep_violation=viol)


SLOWS = (0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4)


def sweep(workloads: dict, c: int, slows=SLOWS) -> pd.DataFrame:
    """workloads: name -> (prepared df, mode).  Session stretch is relative to slow = 1."""
    rows = []
    for name, (d, mode) in workloads.items():
        r1 = run(d, mode, 1.0, c)
        base = r1.pop("_span")
        for s in slows:
            r = run(d, mode, s, c) if s != 1.0 else dict(r1, _span=base)
            span = r.pop("_span")
            ratio = (span / base.reindex(span.index)).replace([np.inf], np.nan)
            r["stretch_median"] = float(np.nanmedian(ratio))
            # duration-weighted mean stretch
            r["stretch_wmean"] = float(span.sum() / base.reindex(span.index).sum())
            r["workload"] = name
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from experiments.s2.synth import make_synthetic
    real = make_synthetic(n_users=12, days=1.0, seed=3)
    d = prepare(real, hit_ratio=0.9)
    c = calibrate_workers(d, 0.5)
    res = sweep({"real-closed": (d, "closed"), "real-open": (d, "open")}, c)
    print(res[["workload", "slow", "wait_mean", "wait_p99", "inflight_peak", "stretch_wmean",
               "dep_violation"]].round(3).to_string())
