"""Subagent fan-out: measurement on Weka and a generative model fitted to it (work item W4).

Part 1 (`extract`) turns a unified Weka frame into three tables (roots, children, spawn events).
Part 2 (`fit_fanout`, `FanoutModel`) is added below it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 1e-6
NEED = ["session_id", "parent_session_id", "req_idx", "t_root_rel", "latency_s", "in_tokens",
        "out_tokens"]


@dataclass
class FanoutTables:
    """Output of `extract`. All times are seconds on the root session's clock (`t_root_rel`).

    roots     one row per root session (index = session_id): calls, duration_s, in_med, out_med,
              children, events, max_live, calls_while_child (parent calls started while >= 1 child
              is alive), plus `call_start` / `call_end` (numpy arrays of the main-stream calls).
    children  one row per child session (index = session_id): root, parent, depth, spawn_idx
              (index of the spawning parent call), event (root-level event number), rank (order
              inside the event), start, end, duration_s, offset_s (start - END of the spawning
              call; negative when the child started while that call was still streaming),
              in_stream (bool), start_frac ((start - call start) / call latency, in-stream
              children only), stagger_s (start - start of the previous child of the event), calls, in_first,
              in_med, in_max, out_med, out_sum, tok_sum, model, sib_calls (own calls started while
              another child of the root is alive).
    events    one row per spawn event = (root, spawning call): size, first_start, last_end,
              wall_s (last child end - spawning call end), next_gap_s (start of the parent's next
              call - spawning call end; NaN if the spawning call is the last), joined (the parent's
              next call starts only after every child of the event has ended), calls_during
              (parent calls started while a child of the event is alive), pos (spawn_idx /
              (calls - 1)).
    """
    roots: pd.DataFrame
    children: pd.DataFrame
    events: pd.DataFrame


def _mode(s: pd.Series):
    m = s.dropna().mode()
    return m.iat[0] if len(m) else None


def max_overlap(start, end) -> int:
    """Largest number of intervals [start, end) alive at once (ends processed before starts)."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    if not len(start):
        return 0
    t = np.concatenate([start, end])
    d = np.concatenate([np.ones(len(start), int), -np.ones(len(end), int)])
    o = np.lexsort((d, t))
    return int(np.cumsum(d[o]).max())


def n_alive(t, start, end) -> np.ndarray:
    """Number of intervals [start, end) containing each time in t."""
    t = np.asarray(t, float)
    s, e = np.sort(np.asarray(start, float)), np.sort(np.asarray(end, float))
    return np.searchsorted(s, t, side="right") - np.searchsorted(e, t, side="right")


def spawning_call(child_start, call_start, call_end) -> np.ndarray:
    """Index of the parent call whose response started each child.

    Rule, in this order:
      1. the parent call IN FLIGHT at the child's start (start < t < end; the last started if
         several). Claude Code executes a tool call as soon as its block has been streamed, so a
         subagent often starts while the spawning response is still being generated: on the full
         Weka release 34% of children start inside a parent call although the parent is in a call
         only about 9% of the time (median root).
      2. otherwise the last parent call that ENDED at or before the child's start;
      3. otherwise call 0.
    Parent calls must be sorted by start.
    """
    child_start = np.asarray(child_start, float)
    call_start, call_end = np.asarray(call_start, float), np.asarray(call_end, float)
    out = np.zeros(len(child_start), int)
    if not len(call_start):
        return out
    order = np.argsort(call_end, kind="stable")
    ends = call_end[order]
    for i, t in enumerate(child_start):
        fl = np.flatnonzero((call_start < t - EPS) & (call_end > t + EPS))
        if len(fl):
            out[i] = fl[-1]
            continue
        k = np.searchsorted(ends, t + EPS, side="right") - 1
        out[i] = order[k] if k >= 0 else 0
    return out


def extract(df: pd.DataFrame) -> FanoutTables:
    """Measure fan-out on a unified frame that has parent links and `t_root_rel` (Weka)."""
    missing = [c for c in NEED if c not in df.columns]
    if missing:
        raise ValueError(f"fanout.extract needs columns {missing}")
    cols = NEED + [c for c in ("model",) if c in df.columns]
    d = df[cols].sort_values(["session_id", "req_idx"], kind="stable").copy()
    if "model" not in d:
        d["model"] = None
    d["start"] = d["t_root_rel"].astype(float)
    d["end"] = d["start"] + d["latency_s"].astype(float).fillna(0.0)
    d["in_tokens"] = d["in_tokens"].astype(float)
    d["out_tokens"] = d["out_tokens"].astype(float)
    d["tok"] = d["in_tokens"] + d["out_tokens"]
    g = d.groupby("session_id", sort=False)
    S = g.agg(parent=("parent_session_id", "first"), start=("start", "min"), end=("end", "max"),
              calls=("req_idx", "size"), in_first=("in_tokens", "first"),
              in_med=("in_tokens", "median"), in_max=("in_tokens", "max"),
              out_med=("out_tokens", "median"), out_sum=("out_tokens", "sum"),
              tok_sum=("tok", "sum"), model=("model", _mode))
    S["duration_s"] = S["end"] - S["start"]
    idx = g.indices
    starts = {s: d["start"].values[i] for s, i in idx.items()}
    ends = {s: d["end"].values[i] for s, i in idx.items()}

    # root of every session and nesting depth
    parent = S["parent"].to_dict()
    root_of, depth = {}, {}
    for s in S.index:
        r, k = s, 0
        while isinstance(parent.get(r), str):
            r, k = parent[r], k + 1
        root_of[s], depth[s] = r, k
    S["root"] = pd.Series(root_of)
    S["depth"] = pd.Series(depth)

    R = S[S["depth"] == 0].drop(columns=["parent", "root", "depth"]).copy()
    C = S[S["depth"] > 0].copy()
    C = C[C["parent"].isin(S.index)]

    sp = np.zeros(len(C), int)
    off = np.zeros(len(C))
    frac = np.full(len(C), np.nan)
    for p, pos in C.groupby("parent", sort=False).indices.items():
        cs = C["start"].values[pos]
        k = spawning_call(cs, starts[p], ends[p])
        sp[pos] = k
        off[pos] = cs - ends[p][k]
        frac[pos] = (cs - starts[p][k]) / np.maximum(ends[p][k] - starts[p][k], EPS)
    C["spawn_idx"] = sp
    C["offset_s"] = off
    C["in_stream"] = off < -EPS
    C["start_frac"] = np.where(C["in_stream"], np.clip(frac, 0.0, 1.0), np.nan)
    C = C.sort_values(["root", "parent", "spawn_idx", "start"], kind="stable")
    key = [C["parent"], C["spawn_idx"]]
    C["rank"] = C.groupby(key, sort=False).cumcount()
    C["stagger_s"] = C.groupby(key, sort=False)["start"].diff()
    C["event"] = C.groupby(key, sort=False).ngroup()

    # sibling overlap: a child's calls started while another child of the same root is alive
    sib = np.zeros(len(C), int)
    for r, pos in C.groupby("root", sort=False).indices.items():
        cs, ce = C["start"].values[pos], C["end"].values[pos]
        for j, i in enumerate(pos):
            t = starts[C.index[i]]
            sib[i] = int((n_alive(t, np.delete(cs, j), np.delete(ce, j)) > 0).sum())
    C["sib_calls"] = sib

    ev = []
    for (p, k), grp in C.groupby(["parent", "spawn_idx"], sort=False):
        ps, pe = starts[p], ends[p]
        last_end = grp["end"].max()
        nxt = ps[k + 1] if k + 1 < len(ps) else np.nan
        during = int(((ps > grp["start"].min() + EPS) & (ps < last_end - EPS)).sum())
        ev.append(dict(event=grp["event"].iat[0], root=grp["root"].iat[0], parent=p, spawn_idx=k,
                       size=len(grp), first_start=grp["start"].min(), last_end=last_end,
                       wall_s=last_end - pe[k], next_gap_s=nxt - pe[k],
                       joined=bool(np.isnan(nxt) or nxt >= last_end - EPS), has_next=not np.isnan(nxt),
                       calls_during=during, pos=k / max(len(ps) - 1, 1),
                       depth=int(grp["depth"].iat[0])))
    E = pd.DataFrame(ev, columns=["event", "root", "parent", "spawn_idx", "size", "first_start",
                                  "last_end", "wall_s", "next_gap_s", "joined", "has_next",
                                  "calls_during", "pos", "depth"])

    R["children"] = C.groupby("root").size().reindex(R.index).fillna(0).astype(int)
    R["events"] = E[E["depth"] == 1].groupby("root").size().reindex(R.index).fillna(0).astype(int)
    ml, cw = [], []
    for r in R.index:
        if R.at[r, "children"]:
            m = C["root"].values == r
            cs, ce = C["start"].values[m], C["end"].values[m]
            ml.append(max_overlap(cs, ce))
            cw.append(int((n_alive(starts[r], cs, ce) > 0).sum()))
        else:
            ml.append(0); cw.append(0)
    R["max_live"] = ml
    R["calls_while_child"] = cw
    R["call_start"] = [starts[r] for r in R.index]
    R["call_end"] = [ends[r] for r in R.index]
    return FanoutTables(R, C, E)


# ----------------------------------------------------------------------------------------------
# Distribution specs. Every fitted distribution is a plain dict (YAML-friendly):
#   {"family": name, <parameters>, "n": sample size, "gof": {...}, "candidates": {...}}
# Named families are tried first; a family is ACCEPTED when its distance to the data
#   D = max |F_empirical - F_fitted|   (Kolmogorov distance)
# is <= D_OK, or when a parametric bootstrap (refit on every replicate) gives p >= P_OK. Among the
# accepted families the one with the smallest D is used; if none is accepted the distribution is
# stored empirically (value table for counts, quantile grid for continuous variables).
# p_boot = 0.0 means "not simulated: D > 1.95 / sqrt(n)", i.e. rejected at alpha = 0.001 outright.
# ----------------------------------------------------------------------------------------------
D_OK = 0.05
P_OK = 0.05
N_BOOT = 200
GRID = 201
_ZETA_KMAX = 100_000


def _zeta_pmf(a: float, lo: int, kmax: int = _ZETA_KMAX):
    k = np.arange(lo, kmax + 1, dtype=float)
    w = k ** (-a)
    return k.astype(int), w / w.sum()


def _zeta_fit(x, lo: int) -> float:
    """MLE of the exponent of a (truncated) discrete power law on {lo..KMAX}: golden section."""
    slog = float(np.mean(np.log(x)))
    k = np.arange(lo, _ZETA_KMAX + 1, dtype=float)
    lk = np.log(k)

    def nll(a):
        return a * slog + np.log(np.sum(np.exp(-a * lk)))
    a, b = 1.05, 6.0
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a); fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a); fd = nll(d)
    return float((a + b) / 2)


def _norm_cdf(z):
    from math import sqrt
    from scipy.special import erf
    return 0.5 * (1.0 + erf(np.asarray(z, float) / sqrt(2.0)))


def _norm_ppf(u):
    from scipy.special import ndtri
    return ndtri(np.asarray(u, float))


def _fit_named(x, family: str, lo: int = 1) -> dict:
    x = np.asarray(x, float)
    if family == "geometric":            # P(X = lo + j) = p (1-p)^j
        return {"family": family, "lo": int(lo), "p": float(1.0 / (1.0 + max(x.mean() - lo, 1e-9)))}
    if family == "zeta":                 # P(X = k) ~ k^-a, k >= lo
        return {"family": family, "lo": int(lo), "a": _zeta_fit(x, lo)}
    if family == "dlnorm":               # X = max(lo, round(exp(N(mu, sigma)))); moments of log x
        lx = np.log(x)
        return {"family": family, "lo": int(lo), "mu": float(lx.mean()),
                "sigma": float(max(lx.std(ddof=1) if len(x) > 1 else 0.0, 1e-6))}
    if family == "lognormal":            # log X ~ N(mu, sigma); MLE
        lx = np.log(x)
        return {"family": family, "mu": float(lx.mean()),
                "sigma": float(max(lx.std(ddof=1) if len(x) > 1 else 0.0, 1e-6))}
    if family == "beta":                 # method of moments on [0, 1]
        m, v = float(x.mean()), float(max(x.var(ddof=1), 1e-9))
        c = max(m * (1 - m) / v - 1, 1e-3)
        return {"family": family, "a": float(m * c), "b": float((1 - m) * c)}
    raise ValueError(family)


def dist_cdf(spec: dict, x) -> np.ndarray:
    """P(X <= x) under a spec."""
    x = np.asarray(x, float)
    f = spec["family"]
    if f == "geometric":
        j = np.floor(x) - spec["lo"]
        return np.where(j >= 0, 1.0 - (1.0 - spec["p"]) ** (np.clip(j, 0, None) + 1), 0.0)
    if f == "zeta":
        k, p = _zeta_pmf(spec["a"], spec["lo"])
        c = np.cumsum(p)
        i = np.clip(np.floor(x).astype(np.int64) - spec["lo"], -1, len(c) - 1)
        return np.where(i >= 0, c[np.clip(i, 0, None)], 0.0)
    if f == "dlnorm":
        z = (np.log(np.floor(np.maximum(x, 0)) + 0.5) - spec["mu"]) / spec["sigma"]
        return np.where(x >= spec["lo"], _norm_cdf(z), 0.0)
    if f == "lognormal":
        return np.where(x > 0, _norm_cdf((np.log(np.maximum(x, 1e-300)) - spec["mu"]) / spec["sigma"]), 0.0)
    if f == "beta":
        from scipy.special import betainc
        return betainc(spec["a"], spec["b"], np.clip(x, 0.0, 1.0))
    if f == "empirical_table":
        v, p = np.asarray(spec["values"], float), np.asarray(spec["probs"], float)
        return np.concatenate([[0.0], np.cumsum(p)])[np.searchsorted(v, x, side="right")]
    if f == "empirical_quantiles":
        q = np.asarray(spec["quantiles"], float)
        return np.interp(x, q, np.linspace(0, 1, len(q)), left=0.0, right=1.0)
    raise ValueError(f)


def dist_ppf(spec: dict, u) -> np.ndarray:
    """Inverse CDF (used for sampling and for the Gaussian-copula child features)."""
    u = np.clip(np.asarray(u, float), 1e-12, 1 - 1e-12)
    f = spec["family"]
    if f == "geometric":
        return spec["lo"] + np.floor(np.log1p(-u) / np.log1p(-min(spec["p"], 1 - 1e-12)))
    if f == "zeta":
        k, p = _zeta_pmf(spec["a"], spec["lo"])
        return k[np.minimum(np.searchsorted(np.cumsum(p), u, side="left"), len(k) - 1)].astype(float)
    if f == "dlnorm":
        return np.maximum(spec["lo"], np.round(np.exp(spec["mu"] + spec["sigma"] * _norm_ppf(u))))
    if f == "lognormal":
        return np.exp(spec["mu"] + spec["sigma"] * _norm_ppf(u))
    if f == "beta":
        from scipy.special import betaincinv
        return betaincinv(spec["a"], spec["b"], u)
    if f == "empirical_table":
        v, p = np.asarray(spec["values"], float), np.asarray(spec["probs"], float)
        return v[np.minimum(np.searchsorted(np.cumsum(p), u, side="left"), len(v) - 1)]
    if f == "empirical_quantiles":
        q = np.asarray(spec["quantiles"], float)
        g = np.linspace(0, 1, len(q))
        if spec.get("log"):
            return np.exp(np.interp(u, g, np.log(q)))
        return np.interp(u, g, q)
    raise ValueError(f)


def dist_draw(spec: dict, rng, size=None) -> np.ndarray:
    return dist_ppf(spec, rng.random(size))


def _kolmogorov(x, spec) -> float:
    """max |F_emp - F_fit| evaluated at the data points (both sides of each jump)."""
    xs = np.sort(np.asarray(x, float))
    n = len(xs)
    v, cnt = np.unique(xs, return_counts=True)
    hi = np.cumsum(cnt) / n
    lo = hi - cnt / n
    F = dist_cdf(spec, v)
    if spec["family"] in ("geometric", "zeta", "dlnorm", "empirical_table"):
        # discrete model: compare the CDFs at the support points only
        return float(np.max(np.abs(F - hi)))
    return float(max(np.max(np.abs(F - hi)), np.max(np.abs(F - lo))))


def _empirical(x, kind: str) -> dict:
    x = np.asarray(x, float)
    if kind == "count":
        v, c = np.unique(x, return_counts=True)
        return {"family": "empirical_table", "values": [int(a) for a in v],
                "probs": [float(a) for a in c / c.sum()]}
    q = np.quantile(x, np.linspace(0, 1, GRID))
    return {"family": "empirical_quantiles", "log": bool(kind == "positive" and x.min() > 0),
            "quantiles": [float(a) for a in q]}


_FAMILIES = {"count": ("geometric", "zeta", "dlnorm"), "positive": ("lognormal",), "unit": ("beta",)}


def fit_dist(x, kind: str, lo: int = 1, seed: int = 0, families=None, n_boot: int = N_BOOT,
             default: float | None = None) -> dict:
    """Fit one variable. kind: "count" (integers >= lo), "positive" (real > 0), "unit" ([0, 1]).
    With no observations: a constant at `default` if given, else ValueError."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        if default is None:
            raise ValueError("fit_dist: no data")
        return {"family": "empirical_quantiles", "log": False, "quantiles": [float(default)] * 2,
                "n": 0, "gof": {"rule": f"no observations; constant {default} used"}, "candidates": {}}
    if kind == "positive":
        x = np.maximum(x, 1e-3)
    if kind == "unit":
        x = np.clip(x, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    cands = {}
    for fam in (families if families is not None else _FAMILIES[kind]):
        xx = np.clip(x, 1e-4, 1 - 1e-4) if fam == "beta" else x
        try:
            spec = _fit_named(xx, fam, lo)
            d = _kolmogorov(x, spec)
            ge = 0
            # D beyond the alpha = 0.001 Kolmogorov bound (which is conservative when parameters
            # are estimated): rejected without simulation, p recorded as 0.
            hopeless = d > 1.95 / np.sqrt(n) and d > D_OK
            for _ in range(0 if hopeless else n_boot):
                xb = dist_draw(spec, rng, n)
                if fam == "beta":
                    xb = np.clip(xb, 1e-4, 1 - 1e-4)
                ge += _kolmogorov(xb, _fit_named(xb, fam, lo)) >= d
            p = 0.0 if hopeless else (ge + 1) / (n_boot + 1) if n_boot else float("nan")
        except (FloatingPointError, ValueError, ZeroDivisionError) as e:   # pragma: no cover
            cands[fam] = {"error": str(e)}
            continue
        cands[fam] = {"params": {k: v for k, v in spec.items() if k != "family"},
                      "D": round(d, 4), "p_boot": round(float(p), 4),
                      "accepted": bool(d <= D_OK or (n_boot and p >= P_OK))}
    ok = [f for f, c in cands.items() if c.get("accepted")]
    if ok:
        best = min(ok, key=lambda f: cands[f]["D"])
        spec = {"family": best, **cands[best]["params"]}
        spec["gof"] = {"D": cands[best]["D"], "p_boot": cands[best]["p_boot"],
                       "rule": f"accepted: D <= {D_OK} or bootstrap p >= {P_OK}"}
    else:
        spec = _empirical(x, kind)
        spec["gof"] = {"D": 0.0, "rule": "no named family accepted; empirical distribution stored"}
    spec["n"] = int(n)
    spec["candidates"] = {f: {k: v for k, v in c.items() if k != "params"} | (
        {"params": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in c["params"].items()}}
        if "params" in c else {}) for f, c in cands.items()}
    return spec


# ----------------------------------------------------------------------------------------------
# Generative model
# ----------------------------------------------------------------------------------------------
ASSUMPTIONS = [
    "A1 (transfer). Fan-out depends on the parent session only through features Weka shares with "
    "the other traces: the bucket of ONE shared feature (default: number of main-stream calls) "
    "sets P(session spawns) and the number of spawn events. Nothing else about the parent is "
    "used. This cannot be tested: no other public trace has parent-child links.",
    "A2. Given the bucket, spawn events are placed independently of each other and of the parent's "
    "gaps, token counts and tools (relative position ~ one pooled distribution).",
    "A3. Batch size, child timing and JOIN behaviour do not depend on the parent's features at "
    "all (pooled over all spawning roots).",
    "A4. Child length and token targets depend on the batch size class (1, 2-3, 4+) and on a "
    "per-root random effect, not on the parent's shared features (Spearman |rho| < 0.1 between "
    "child calls/duration and parent calls/duration on Weka).",
    "A5. Depth is 1: children never spawn (true of every session in the Weka release, whose "
    "subagent entries carry no nested subagents).",
]
CHILD_VARS = ["calls", "duration_s", "in_first", "in_med", "out_med"]
SIZE_CLASSES = ((1, 1), (2, 3), (4, 10 ** 9))      # batch-size classes for the child shift
SHARED_FEATURES = ("calls", "duration_s", "in_med")
STAGGER_SPLIT = 4                                   # batches above this size get their own stagger


def _size_class(m) -> np.ndarray:
    m = np.asarray(m)
    return np.where(m <= 1, 0, np.where(m <= 3, 1, 2))


def _plain(o):
    """numpy / pandas scalars and containers -> plain python (for YAML)."""
    if isinstance(o, dict):
        return {str(k) if not isinstance(k, (int, str)) else k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o)
    return o


def _wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(c - h, 0)), float(min(c + h, 1))]


def _bernoulli(k, n) -> dict:
    k, n = int(k), int(n)
    return {"p": float(k / n) if n else float("nan"), "k": k, "n": n, "ci95": _wilson(k, n)}


def _betabinom_fit(k, n) -> dict:
    """Beta-binomial MLE on a (mean, concentration) grid: p_root ~ Beta(m c, (1-m) c)."""
    from scipy.special import betaln
    k, n = np.asarray(k, float), np.asarray(n, float)
    best = (np.inf, 0.5, 1.0)
    for m in np.linspace(0.02, 0.98, 49):
        for c in np.exp(np.linspace(np.log(0.05), np.log(200), 60)):
            a, b = m * c, (1 - m) * c
            nll = -np.sum(betaln(k + a, n - k + b) - betaln(a, b))
            if nll < best[0]:
                best = (nll, m, c)
    _, m, c = best
    pooled = float(k.sum() / n.sum())
    nll0 = -np.sum(k * np.log(pooled) + (n - k) * np.log1p(-pooled)) if 0 < pooled < 1 else np.inf
    return {"family": "beta_binomial", "a": float(m * c), "b": float((1 - m) * c), "mean": float(m),
            "pooled_p": pooled, "n_roots": int(len(k)), "n_events": int(n.sum()),
            "gof": {"nll_beta_binomial": float(best[0]), "nll_single_bernoulli": float(nll0),
                    "note": "log-likelihoods exclude the binomial coefficients (same in both)"}}


def _anova_icc(x, g) -> float:
    """One-way ANOVA intraclass correlation of x by group g (groups of size >= 2 only)."""
    d = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(g)})
    n = d.groupby("g")["x"].transform("size")
    d = d[n > 1]
    if d["g"].nunique() < 2 or len(d) <= d["g"].nunique():
        return 0.0
    gm = d.groupby("g")["x"].transform("mean")
    within = float(((d["x"] - gm) ** 2).sum() / (len(d) - d["g"].nunique()))
    tot = float(d["x"].var())
    return float(np.clip(1 - within / tot, 0.0, 0.95)) if tot > 0 else 0.0


def _scores(x) -> np.ndarray:
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    return _norm_ppf((rankdata(x) - 0.5) / len(x))


def _subset(t: FanoutTables, roots) -> FanoutTables:
    roots = pd.Index(roots)
    return FanoutTables(t.roots.loc[roots], t.children[t.children["root"].isin(roots)],
                        t.events[t.events["root"].isin(roots)])


FanoutTables.subset = _subset


def _bucket_of(value, edges) -> int | None:
    if value is None or not np.isfinite(value):
        return None
    return int(np.searchsorted(np.asarray(edges, float), float(value), side="left"))


def fit_fanout(weka_df, bucket_feature: str = "calls", n_buckets: int = 3, seed: int = 0,
               n_boot: int = N_BOOT, size_root_effect: bool = True) -> "FanoutModel":
    """Fit the fan-out model on a unified Weka frame (or on `FanoutTables` from `extract`).

    Structure (every distribution is fitted with `fit_dist`: named family if accepted, empirical
    otherwise; all choices, parameters, sample sizes and fits are in `model.params`):
      bucket      quantile bucket of ONE shared parent feature (`bucket_feature`, one of
                  SHARED_FEATURES), n_buckets in {2, 3}
      p_spawn     P(root has >= 1 child | bucket)                      Bernoulli per bucket
      n_events    number of spawn events | spawns, bucket               count dist per bucket
      position    relative position k/(calls-1) of a spawning call      pooled, iid per event
      size        children per spawn event                              pooled count dist, with
                  a per-root random effect (Gaussian copula; size_root_effect=False disables it)
      timing      first child: in-stream with prob p, at a fraction of the call's latency, else a
                  delay after the call ends; later children: stagger after the previous one
      join        P(parent waits for the whole batch) ~ Beta per root (beta-binomial)
      child       (calls, duration_s, in_first, in_med, out_med): marginals + Gaussian copula with
                  a per-root random effect and a mean shift by batch-size class
    """
    t = weka_df if isinstance(weka_df, FanoutTables) else extract(weka_df)
    R, C, E = t.roots, t.children, t.events
    C, E = C[C["depth"] == 1], E[E["depth"] == 1]
    if bucket_feature not in SHARED_FEATURES:
        raise ValueError(f"bucket_feature must be one of {SHARED_FEATURES}")
    if n_buckets not in (1, 2, 3):
        raise ValueError("n_buckets must be 1, 2 or 3")
    sp = R[R["children"] > 0]
    if len(sp) < 5 or len(C) < 10:
        raise ValueError("too few spawning sessions to fit a fan-out model")
    P: dict = {"meta": {
        "model": "agentgen.sessions.fanout.FanoutModel", "version": 1,
        "n_roots": len(R), "n_spawning_roots": len(sp), "n_children": len(C), "n_events": len(E),
        "max_depth_observed": int(t.children["depth"].max()) if len(t.children) else 0,
        "selection_rule": f"named family accepted if Kolmogorov D <= {D_OK} or parametric-bootstrap "
                          f"p >= {P_OK} ({n_boot} replicates, refit each time); smallest D wins; "
                          "otherwise empirical",
        "assumptions": ASSUMPTIONS, "seed": seed}}

    # --- bucket of the shared parent feature
    x = R[bucket_feature].astype(float)
    edges = [float(v) for v in np.unique(np.quantile(x, np.arange(1, n_buckets) / n_buckets))]
    b = np.searchsorted(edges, x.values, side="left")
    nb = len(edges) + 1
    P["bucket"] = {"feature": bucket_feature, "edges": edges,
                   "rule": "bucket = number of edges strictly below the value (value <= edge[0] "
                           "-> 0); missing/NaN feature -> pooled parameters",
                   "n_per_bucket": [int((b == i).sum()) for i in range(nb)]}
    spawns = (R["children"] > 0).values
    P["p_spawn"] = {"by_bucket": [_bernoulli(spawns[b == i].sum(), (b == i).sum()) for i in range(nb)],
                    "pooled": _bernoulli(spawns.sum(), len(R))}
    ev = R["events"].values
    by = []
    for i in range(nb):
        xi = ev[(b == i) & spawns]
        by.append(fit_dist(xi, "count", seed=seed + i, n_boot=n_boot) if len(xi) >= 8 else None)
    pooled = fit_dist(ev[spawns], "count", seed=seed + 10, n_boot=n_boot)
    P["n_events"] = {"by_bucket": [s if s is not None else {"use": "pooled"} for s in by],
                     "pooled": pooled,
                     "cap": "at sampling time capped at max(1, calls // 2) "
                            f"(largest observed events/calls = {float((R['events'] / R['calls']).max()):.3f})"}

    # --- where and how many
    gaps = E.sort_values(["root", "spawn_idx"]).groupby("root")["spawn_idx"].diff().dropna()
    P["position"] = {"dist": fit_dist(E["pos"], "unit", seed=seed + 20, n_boot=n_boot),
                     "diagnostics": {
                         "share_of_consecutive_events_on_adjacent_calls": float((gaps == 1).mean()) if len(gaps) else None,
                         "note": "events are placed iid; duplicates move to the nearest free call"}}
    P["size"] = {"dist": fit_dist(E["size"], "count", seed=seed + 30, n_boot=n_boot),
                 "icc_score_by_root": (_anova_icc(_scores(E["size"].values), E["root"].values)
                                       if size_root_effect else 0.0),
                 "note": "size = quantile of Phi(sqrt(icc) * a_root + sqrt(1 - icc) * e), a_root ~ "
                         "N(0,1) once per session: batch sizes of one session are correlated",
                 "diagnostics": {"icc_log_size_by_root": _anova_icc(np.log(E["size"]), E["root"])}}

    # --- timing inside an event
    first = C[C["rank"] == 0]
    later = C[C["rank"] > 0]
    post = first.loc[~first["in_stream"], "offset_s"].clip(lower=1e-3)
    big = later.groupby("event")["rank"].transform("size").values + 1 > STAGGER_SPLIT
    stag = {}
    for name, sel in (("small", ~big), ("large", big)):
        xs = later.loc[sel, "stagger_s"].clip(lower=1e-3)
        stag[name] = (fit_dist(xs, "positive", seed=seed + 42 + (name == "large"), n_boot=n_boot)
                      if len(xs) >= 30 else None)
    if stag["small"] is None and len(later) >= 8:
        stag["small"] = fit_dist(later["stagger_s"].clip(lower=1e-3), "positive", seed=seed + 42,
                                 n_boot=n_boot)
    live_ev = C.groupby("event").apply(lambda g: max_overlap(g["start"].values, g["end"].values))
    P["timing"] = {
        "first_in_stream": _bernoulli(first["in_stream"].sum(), len(first)),
        "first_start_frac": fit_dist(first.loc[first["in_stream"], "start_frac"], "unit",
                                     seed=seed + 40, n_boot=n_boot, default=1.0),
        "first_delay_after_end_s": fit_dist(post, "positive", seed=seed + 41, n_boot=n_boot, default=0.5),
        "stagger_s": stag,
        "stagger_split": f"'small' for batches of <= {STAGGER_SPLIT} children, 'large' above "
                         "(falls back to 'small' when there are < 30 observations)",
        "max_parallel": int(max(live_ev.max(), 1)),
        "max_parallel_note": "largest number of children of one event alive at once in the data; "
                             "a later child of a batch waits for a slot. On Weka this is 10, which "
                             "is also the release's own filter (peak concurrent subagents <= 10), "
                             "so it is a property of the client AND of the sample selection.",
        "note": "first child: with prob first_in_stream it starts while the spawning call is still "
                "streaming, at start_frac of that call's latency; otherwise first_delay after the "
                "call ends. Child j > 0 starts stagger_s after child j-1, or later if max_parallel "
                "children of the batch are still running."}

    # --- join
    en = E[E["has_next"]]
    per = en.groupby("root")["joined"].agg(["sum", "size"])
    lag = (en.loc[en["joined"], "next_gap_s"] - en.loc[en["joined"], "wall_s"]).clip(lower=1e-3)
    P["join"] = {
        "p_root": _betabinom_fit(per["sum"].values, per["size"].values),
        "lag_s": fit_dist(lag, "positive", seed=seed + 50, n_boot=n_boot, default=1.0),
        "diagnostics": {
            "joined_share_by_size_class": [
                _bernoulli(en.loc[_size_class(en["size"]) == c, "joined"].sum(),
                           (_size_class(en["size"]) == c).sum()) for c in range(3)],
            "roots_always_join": int((per["sum"] == per["size"]).sum()),
            "roots_never_join": int((per["sum"] == 0).sum()), "roots_mixed": int(
                ((per["sum"] > 0) & (per["sum"] < per["size"])).sum())},
        "note": "joined = the parent's next call starts only after every child of the event has "
                "ended; p_root is drawn once per session; lag_s = time from the last child's end "
                "to the parent's next call."}

    # --- children: marginals + Gaussian copula with root effect and size-class shift
    cls = _size_class(C.groupby("event")["rank"].transform("size").values)
    marg, Z = {}, np.zeros((len(C), len(CHILD_VARS)))
    for j, v in enumerate(CHILD_VARS):
        xv = C[v].astype(float).clip(lower=1 if v != "duration_s" else 1e-2)
        marg[v] = fit_dist(xv, "count" if v == "calls" else "positive", seed=seed + 60 + j,
                           n_boot=n_boot)
        Z[:, j] = _scores(xv.values)
    shift = np.zeros((3, len(CHILD_VARS)))
    for c in range(3):
        if (cls == c).sum() >= 5:
            shift[c] = Z[cls == c].mean(axis=0)
    resid = Z - shift[cls]
    sd = resid.std(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(resid, rowvar=False))     # constant column -> 0
    np.fill_diagonal(corr, 1.0)
    icc = [_anova_icc(resid[:, j], C["root"].values) for j in range(len(CHILD_VARS))]
    P["child"] = {"vars": CHILD_VARS, "marginals": marg, "size_classes": ["1", "2-3", "4+"],
                  "n_per_size_class": [int((cls == c).sum()) for c in range(3)],
                  "score_shift_by_size_class": shift, "score_resid_sd": sd, "score_corr": corr,
                  "icc_by_root": icc,
                  "note": "normal score z = shift[class] + sd * (sqrt(icc) * b_root + sqrt(1 - icc) "
                          "* e); b_root, e ~ N(0, score_corr); value = marginal quantile of Phi(z)"}

    # --- model used by the child relative to the parent
    if "model" in C and C["model"].notna().any():
        pm = R["model"].reindex(C["root"]).values
        cm = C["model"].values.astype(str)
        same = cm == pm.astype(str)
        small = np.array(["haiku" in m for m in cm]) & ~same
        n = len(C)
        P["model_rel"] = {"probs": {"same": float(same.mean()), "haiku": float(small.mean()),
                                    "other": float(1 - same.mean() - small.mean())}, "n": n,
                          "note": "per child: same main model as the parent / a haiku-class model "
                                  "/ another model. Drawn once per event."}
    else:
        P["model_rel"] = {"probs": {"same": 1.0, "haiku": 0.0, "other": 0.0}, "n": 0}
    return FanoutModel(_plain(P))


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parent_arrays(parent_features, parent_calls):
    """-> (n_calls, latency array or None, in_tokens array or None)."""
    if parent_calls is None:
        n = parent_features.get("calls") if parent_features else None
        if n is None or not np.isfinite(n):
            raise ValueError("need parent_calls or parent_features['calls']")
        return int(n), None, None
    if isinstance(parent_calls, (int, np.integer)):
        return int(parent_calls), None, None
    calls = list(parent_calls)
    lat = [_get(c, "latency_s") for c in calls]
    lat = None if any(v is None for v in lat) else np.asarray(lat, float)
    tok = [_get(c, "in_tokens") for c in calls]
    tok = None if any(v is None for v in tok) else np.asarray(tok, float)
    return len(calls), lat, tok


class FanoutModel:
    """Fitted fan-out model. `params` is a plain dict (see `fit_fanout`); `to_yaml` writes it."""

    def __init__(self, params: dict):
        self.params = params
        c = params["child"]
        self._shift = np.asarray(c["score_shift_by_size_class"], float)
        self._sd = np.asarray(c["score_resid_sd"], float)
        self._icc = np.asarray(c["icc_by_root"], float)
        corr = np.asarray(c["score_corr"], float)
        w, v = np.linalg.eigh((corr + corr.T) / 2)
        self._chol = v * np.sqrt(np.clip(w, 1e-9, None))    # A with A A^T = corr (PSD-safe)

    # ---- persistence
    def to_yaml(self, path) -> None:
        import yaml
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            yaml.safe_dump(self.params, f, sort_keys=False, width=110, default_flow_style=None)

    @classmethod
    def from_yaml(cls, path) -> "FanoutModel":
        import yaml
        with open(path, encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    # ---- pieces
    def bucket(self, parent_features, parent_calls=None) -> int | None:
        """Bucket index of a parent; None (-> pooled parameters) if the feature is unavailable."""
        feat = self.params["bucket"]["feature"]
        v = (parent_features or {}).get(feat)
        if (v is None or not np.isfinite(v)) and parent_calls is not None:
            n, _, tok = _parent_arrays(parent_features, parent_calls)
            if feat == "calls":
                v = n
            elif feat == "in_med" and tok is not None and len(tok):
                v = float(np.median(tok))
        return _bucket_of(v, self.params["bucket"]["edges"])

    def p_spawn(self, bucket) -> float:
        ps = self.params["p_spawn"]
        return ps["pooled"]["p"] if bucket is None else ps["by_bucket"][bucket]["p"]

    def _events_spec(self, bucket) -> dict:
        ne = self.params["n_events"]
        s = ne["pooled"] if bucket is None else ne["by_bucket"][bucket]
        return ne["pooled"] if "family" not in s else s

    def _child_features(self, size_class: int, b_root, rng) -> dict:
        e = self._chol @ rng.standard_normal(len(CHILD_VARS))
        z = self._shift[size_class] + self._sd * (np.sqrt(self._icc) * b_root + np.sqrt(1 - self._icc) * e)
        u = _norm_cdf(z)
        m = self.params["child"]["marginals"]
        x = {v: float(dist_ppf(m[v], u[j])) for j, v in enumerate(CHILD_VARS)}
        calls = max(1, int(round(x["calls"])))
        return {"calls": calls, "duration_s": float(x["duration_s"]),
                "first_prompt": int(round(x["in_first"])), "in_tokens_med": float(x["in_med"]),
                "out_tokens_med": float(x["out_med"])}

    # ---- sampling
    def sample(self, parent_features, parent_calls=None, rng=None, force_spawn: bool | None = None,
               candidates=None) -> list[dict]:
        """Sample the children of ONE parent (root) session.

        parent_features  dict of shared features (canonical x_s names); only
                         params["bucket"]["feature"] is read ("calls" by default; for "in_med" pass
                         key "in_med" = median prompt length). Missing/NaN -> pooled parameters.
        parent_calls     the parent's calls: an int (count) or a sequence of dicts / objects with
                         optional `latency_s`, `in_tokens` (e.g. `Call`). Only the count and the
                         latency of the spawning call are used.
        rng              numpy Generator (or seed).
        force_spawn      True / False overrides the Bernoulli draw (for conditional generation).
        candidates       optional list of call indices that are allowed to spawn (e.g. calls whose
                         tool is the agent tool); positions are snapped to the nearest free one.

        Returns one dict per child, ordered by (spawn_call, rank):
          event, spawn_call (index into parent_calls), rank, batch_size,
          join (bool: the parent's next call must wait for the whole batch),
          join_lag_s (delay between the last child's end and that next call),
          start_in_stream (bool), start_frac (fraction of the spawning call's latency at which the
          first child starts, else None), start_offset_s (child start minus END of the spawning
          call; negative when in-stream and the latency is known, 0 when it is not),
          features {calls, duration_s, first_prompt, in_tokens_med, out_tokens_med},
          model_rel ("same" | "haiku" | "other"), depth (always 1), bucket.
        """
        rng = np.random.default_rng(rng)
        n_calls, lat, _ = _parent_arrays(parent_features, parent_calls)
        if n_calls <= 0:
            return []
        bucket = self.bucket(parent_features, parent_calls if parent_calls is not None else n_calls)
        spawn = (rng.random() < self.p_spawn(bucket)) if force_spawn is None else bool(force_spawn)
        if not spawn:
            return []
        P = self.params
        free = sorted(set(int(c) for c in candidates if 0 <= int(c) < n_calls)) if candidates is not None \
            else list(range(n_calls))
        if not free:
            return []
        n_ev = int(dist_draw(self._events_spec(bucket), rng))
        n_ev = max(1, min(n_ev, max(1, n_calls // 2), len(free)))
        # positions: iid relative positions, snapped to distinct allowed calls
        pos = dist_draw(P["position"]["dist"], rng, n_ev) * max(n_calls - 1, 0)
        free_arr, used = np.asarray(free), []
        taken = np.zeros(len(free_arr), bool)
        for p in pos:
            d = np.abs(free_arr - p) + np.where(taken, np.inf, 0.0)
            i = int(np.argmin(d))
            taken[i] = True
            used.append(int(free_arr[i]))
        used.sort()
        tm, jn = P["timing"], P["join"]
        p_join = rng.beta(jn["p_root"]["a"], jn["p_root"]["b"])
        b_root = self._chol @ rng.standard_normal(len(CHILD_VARS))
        rho_s = float(P["size"].get("icc_score_by_root") or 0.0)
        a_root = rng.standard_normal()
        rel_names = list(P["model_rel"]["probs"])
        rel_p = np.asarray([P["model_rel"]["probs"][k] for k in rel_names], float)
        rel_p = rel_p / rel_p.sum()
        out = []
        for e, k in enumerate(used):
            zs = np.sqrt(rho_s) * a_root + np.sqrt(1 - rho_s) * rng.standard_normal()
            m = int(dist_ppf(P["size"]["dist"], _norm_cdf(zs)))
            cls = int(_size_class(m))
            join = bool(rng.random() < p_join)
            lag = float(dist_draw(jn["lag_s"], rng))
            rel = rel_names[int(rng.choice(len(rel_names), p=rel_p))]
            in_stream = bool(rng.random() < tm["first_in_stream"]["p"])
            frac = float(dist_draw(tm["first_start_frac"], rng)) if in_stream else None
            if in_stream:
                off = -(1.0 - frac) * float(lat[k]) if lat is not None else 0.0
            else:
                off = float(dist_draw(tm["first_delay_after_end_s"], rng))
            st = tm["stagger_s"]
            stag = (st.get("large") if m > STAGGER_SPLIT else None) or st.get("small")
            cap = int(tm.get("max_parallel") or 10 ** 9)
            starts, ends = [], []
            for j in range(m):
                feats = self._child_features(cls, b_root, rng)
                if j > 0:
                    off = starts[-1] + (float(dist_draw(stag, rng)) if stag else 0.0)
                    while True:                       # wait for a free slot in the batch
                        alive = [b for a, b in zip(starts, ends) if a <= off < b]
                        if len(alive) < cap:
                            break
                        off = min(alive)
                starts.append(off)
                ends.append(off + feats["duration_s"])
                out.append({"event": e, "spawn_call": k, "rank": j, "batch_size": m, "join": join,
                            "join_lag_s": lag, "start_in_stream": bool(j == 0 and in_stream),
                            "start_frac": frac if j == 0 else None, "start_offset_s": float(off),
                            "features": feats, "model_rel": rel, "depth": 1, "bucket": bucket})
        return out


def place(call_start, call_end, specs, apply_join: bool = True) -> dict:
    """Put sampled children on the parent's clock.

    call_start / call_end: the parent's call times (same clock). Child start = end of its spawning
    call + start_offset_s (never before that call's start); child end = start + duration_s. With
    apply_join, an event with join=True pushes the parent's next call (and everything after it)
    to at least last child end + join_lag_s: calls are only ever delayed, never moved earlier.
    Returns dict(call_start, call_end, child_start, child_end, child_calls) as arrays (children in
    the order of `specs`).
    """
    cs, ce = np.array(call_start, float), np.array(call_end, float)
    n = len(specs)
    st, en = np.zeros(n), np.zeros(n)
    order = sorted(range(n), key=lambda i: (specs[i]["spawn_call"], specs[i]["rank"]))
    i = 0
    while i < n:
        k = specs[order[i]]["spawn_call"]
        grp = []
        while i < n and specs[order[i]]["spawn_call"] == k:
            grp.append(order[i]); i += 1
        for g in grp:
            st[g] = max(ce[k] + specs[g]["start_offset_s"], cs[k])
            en[g] = st[g] + specs[g]["features"]["duration_s"]
        s0 = specs[grp[0]]
        if apply_join and s0["join"] and k + 1 < len(cs):
            need = en[grp].max() + s0["join_lag_s"]
            if need > cs[k + 1]:
                d = need - cs[k + 1]
                cs[k + 1:] += d
                ce[k + 1:] += d
    return {"call_start": cs, "call_end": ce, "child_start": st, "child_end": en,
            "child_calls": np.array([s["features"]["calls"] for s in specs], int)}


# ----------------------------------------------------------------------------------------------
# Measurement shared by real and sampled sessions (characterization and validation)
# ----------------------------------------------------------------------------------------------
def _q(x, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    d = {f"p{int(round(q * 100)):02d}": float(np.quantile(x, q)) for q in qs}
    d.update(mean=float(x.mean()), max=float(x.max()), n=int(len(x)))
    return d


def characterize(t: FanoutTables) -> dict:
    """Descriptive fan-out statistics of a set of root sessions (Part B.1 of the work item)."""
    R, C, E = t.roots, t.children, t.events
    sp = R[R["children"] > 0]
    first = C[C["rank"] == 0]
    later = C[C["rank"] > 0]
    en = E[E["has_next"]]
    per_join = en.groupby("root")["joined"].mean()
    gaps = E.sort_values(["root", "spawn_idx"]).groupby("root")["spawn_idx"].diff().dropna()
    ev_size = C.groupby("event")["rank"].transform("size")
    m = C.join(R[["calls", "duration_s", "in_med", "out_med", "children", "model"]].add_prefix("r_"), on="root")

    def sc(a, b) -> float:
        from scipy.stats import rankdata
        a, b = rankdata(np.asarray(a, float)), rankdata(np.asarray(b, float))   # Spearman
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])
    out = {
        "roots": len(R), "spawning_roots": len(sp), "children": len(C), "events": len(E),
        "share_roots_that_spawn": float(len(sp) / len(R)),
        "subagent_call_share": float(C["calls"].sum() / (C["calls"].sum() + R["calls"].sum())),
        "children_per_spawning_root": _q(sp["children"]),
        "events_per_spawning_root": _q(sp["events"]),
        "children_per_parent_call": {"all_roots_pooled": float(R["children"].sum() / R["calls"].sum()),
                                     "spawning_roots_pooled": float(sp["children"].sum() / sp["calls"].sum()),
                                     "per_spawning_root": _q(sp["children"] / sp["calls"])},
        "p_call_is_spawn_event": {"all_roots_pooled": float(len(E) / R["calls"].sum()),
                                  "spawning_roots_pooled": float(len(E) / sp["calls"].sum()),
                                  "per_spawning_root": _q(sp["events"] / sp["calls"])},
        "position": {"event_pos": _q(E["pos"]),
                     "event_pos_hist10": np.histogram(E["pos"], bins=10, range=(0, 1))[0].tolist(),
                     "first_event_pos": _q(E.sort_values("spawn_idx").groupby("root")["pos"].first()),
                     "first_event_call_index": _q(E.groupby("root")["spawn_idx"].min()),
                     "call_gap_between_consecutive_events": _q(gaps),
                     "share_adjacent_calls": float((gaps == 1).mean()) if len(gaps) else None},
        "children_per_event": {**_q(E["size"]), "share_single": float((E["size"] == 1).mean()),
                               "share_children_in_batches": float((ev_size > 1).mean()),
                               "counts": {int(k): int(v) for k, v in E["size"].value_counts().sort_index().items()}},
        "child_start": {"share_in_stream_all": float(C["in_stream"].mean()),
                        "share_in_stream_first": float(first["in_stream"].mean()),
                        "first_start_frac_of_call": _q(first.loc[first["in_stream"], "start_frac"]),
                        "first_delay_after_call_end_s": _q(first.loc[~first["in_stream"], "offset_s"]),
                        "stagger_between_batch_children_s": _q(later["stagger_s"])},
        "child_length": {"calls": _q(C["calls"]), "duration_s": _q(C["duration_s"]),
                         "in_first": _q(C["in_first"]), "in_med": _q(C["in_med"]),
                         "in_max": _q(C["in_max"]), "out_med": _q(C["out_med"]),
                         "tokens_total": _q(C["tok_sum"]),
                         "spearman_calls_duration": sc(C["calls"], C["duration_s"]),
                         "icc_log_calls_by_root": _anova_icc(np.log(C["calls"]), C["root"]),
                         "icc_log_duration_by_root": _anova_icc(np.log(C["duration_s"].clip(lower=0.01)), C["root"]),
                         "median_calls_by_batch_size_class": {
                             k: float(C.loc[_size_class(ev_size) == i, "calls"].median())
                             for i, k in enumerate(("1", "2-3", "4+")) if (_size_class(ev_size) == i).any()}},
        "child_vs_parent_spearman": {f"{a}~parent_{b}": sc(m[a], m["r_" + b])
                                     for a in ("calls", "duration_s", "in_med", "in_first", "out_med")
                                     for b in ("calls", "duration_s", "in_med", "children")},
        "child_relative_to_parent": {
            "child_calls_over_parent_calls": _q(m["calls"] / m["r_calls"]),
            "child_duration_over_parent_duration": _q(m["duration_s"] / m["r_duration_s"].clip(lower=1e-3)),
            "child_in_med_over_parent_in_med": _q(m["in_med"] / m["r_in_med"])},
        "simultaneous_children": {"max_live_per_spawning_root": _q(sp["max_live"]),
                                  "share_spawning_roots_with_2plus": float((sp["max_live"] >= 2).mean()),
                                  "counts": {int(k): int(v) for k, v in sp["max_live"].value_counts().sort_index().items()},
                                  "share_child_calls_while_sibling_alive": float(C["sib_calls"].sum() / C["calls"].sum())},
        "join": {"share_events_joined": float(en["joined"].mean()),
                 "by_size_class": {k: float(en.loc[_size_class(en["size"]) == i, "joined"].mean())
                                   for i, k in enumerate(("1", "2-3", "4+")) if (_size_class(en["size"]) == i).any()},
                 "roots_always": int((per_join == 1).sum()), "roots_never": int((per_join == 0).sum()),
                 "roots_mixed": int(((per_join > 0) & (per_join < 1)).sum()),
                 "parent_calls_during_non_joined_event": _q(en.loc[~en["joined"], "calls_during"]),
                 "lag_last_child_end_to_next_call_s": _q(en.loc[en["joined"], "next_gap_s"] - en.loc[en["joined"], "wall_s"]),
                 "share_parent_calls_while_child_alive_spawning_roots": float(sp["calls_while_child"].sum() / sp["calls"].sum()),
                 "share_children_ending_after_parent_last_call": float((m["end"] > R["end"].reindex(m["root"]).values).mean())},
        "nesting": {"max_depth": int(C["depth"].max()) if len(C) else 0,
                    "children_by_depth": {int(k): int(v) for k, v in C["depth"].value_counts().items()}},
    }
    if C["model"].notna().any():
        same = m["model"].astype(str) == m["r_model"].astype(str)
        out["model"] = {"share_same_as_parent": float(same.mean()),
                        "share_haiku_child": float(m["model"].astype(str).str.contains("haiku").mean()),
                        "child_models": {str(k): int(v) for k, v in C["model"].value_counts().items()},
                        "parent_models": {str(k): int(v) for k, v in R["model"].value_counts().items()}}
    return _plain(out)


def _uniform_call_times(start, duration, calls):
    """Approximate call start times of a child: `calls` starts spread evenly over its duration."""
    return [s + d * np.arange(int(c)) / max(int(c), 1) for s, d, c in zip(start, duration, calls)]


def _sibling_calls(start, end, calls) -> int:
    """Child calls (uniform approximation) started while ANOTHER child of the root is alive."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    tot = 0
    for j, t in enumerate(_uniform_call_times(start, end - start, calls)):
        tot += int((n_alive(t, np.delete(start, j), np.delete(end, j)) > 0).sum())
    return tot


def summary_real(t: FanoutTables) -> dict:
    """Validation summary of real roots. `sib_calls` uses the same uniform-spacing approximation as
    sampled sessions (`sib_calls_exact` keeps the measured value)."""
    R, C = t.roots, t.children
    sib = []
    grp = C.groupby("root", sort=False).indices
    for r in R.index:
        pos = grp.get(r)
        sib.append(0 if pos is None else _sibling_calls(C["start"].values[pos], C["end"].values[pos],
                                                         C["calls"].values[pos]))
    return {"calls": R["calls"].values.astype(float), "children": R["children"].values.astype(float),
            "max_live": R["max_live"].values.astype(float),
            "calls_while_child": R["calls_while_child"].values.astype(float),
            "sib_calls": np.asarray(sib, float),
            "sib_calls_exact": C.groupby("root")["sib_calls"].sum().reindex(R.index).fillna(0).values.astype(float),
            "child_calls_total": C.groupby("root")["calls"].sum().reindex(R.index).fillna(0).values.astype(float),
            "c_calls": C["calls"].values.astype(float), "c_duration_s": C["duration_s"].values.astype(float),
            "c_in_first": C["in_first"].values.astype(float), "c_in_med": C["in_med"].values.astype(float),
            "c_out_med": C["out_med"].values.astype(float)}


def summary_sampled(roots: pd.DataFrame, sampler, rng, apply_join: bool = True) -> dict:
    """Sample fan-out for every root in `roots` (their real call timeline is the parent) and
    measure it like `summary_real`. `sampler(features, calls, rng) -> child specs`."""
    rng = np.random.default_rng(rng)
    out = {k: [] for k in ("calls", "children", "max_live", "calls_while_child", "sib_calls",
                           "child_calls_total")}
    cc = {k: [] for k in ("c_calls", "c_duration_s", "c_in_first", "c_in_med", "c_out_med")}
    for _, r in roots.iterrows():
        cs, ce = r["call_start"], r["call_end"]
        feats = {"calls": float(r["calls"]), "duration_s": float(r["duration_s"]), "in_med": float(r["in_med"])}
        specs = sampler(feats, [{"latency_s": float(b - a)} for a, b in zip(cs, ce)], rng)
        out["calls"].append(len(cs)); out["children"].append(len(specs))
        if not specs:
            for k in ("max_live", "calls_while_child", "sib_calls", "child_calls_total"):
                out[k].append(0)
            continue
        pl = place(cs, ce, specs, apply_join=apply_join)
        out["max_live"].append(max_overlap(pl["child_start"], pl["child_end"]))
        out["calls_while_child"].append(int((n_alive(pl["call_start"], pl["child_start"], pl["child_end"]) > 0).sum()))
        out["sib_calls"].append(_sibling_calls(pl["child_start"], pl["child_end"], pl["child_calls"]))
        out["child_calls_total"].append(int(pl["child_calls"].sum()))
        for s in specs:
            f = s["features"]
            cc["c_calls"].append(f["calls"]); cc["c_duration_s"].append(f["duration_s"])
            cc["c_in_first"].append(f["first_prompt"]); cc["c_in_med"].append(f["in_tokens_med"])
            cc["c_out_med"].append(f["out_tokens_med"])
    return {k: np.asarray(v, float) for k, v in {**out, **cc}.items()}


def w1(a, b, n: int = 2001) -> float:
    """1-Wasserstein distance between two samples (quantile integral; sizes may differ)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan")
    u = (np.arange(n) + 0.5) / n
    return float(np.mean(np.abs(np.quantile(a, u) - np.quantile(b, u))))


METRICS = ["spawn_share_abs", "children_w1log", "children_spawning_w1log", "max_live_w1",
           "multi_live_share_abs", "sibling_call_share_abs", "parent_calls_while_child_abs",
           "subagent_call_share_abs", "child_calls_w1log", "child_duration_w1log",
           "child_in_med_w1log", "child_in_first_w1log", "child_out_med_w1log"]


def _stats(s: dict) -> dict:
    sp = s["children"] > 0
    return {"spawn_share": float(sp.mean()),
            "multi_live_share": float((s["max_live"][sp] >= 2).mean()) if sp.any() else float("nan"),
            "sibling_call_share": float(s["sib_calls"].sum() / max(s["child_calls_total"].sum(), 1)),
            "parent_calls_while_child": float(s["calls_while_child"].sum() / max(s["calls"].sum(), 1)),
            "subagent_call_share": float(s["child_calls_total"].sum() / max(s["child_calls_total"].sum() + s["calls"].sum(), 1)),
            "children_median_spawning": float(np.median(s["children"][sp])) if sp.any() else float("nan"),
            "children_p90_spawning": float(np.quantile(s["children"][sp], 0.9)) if sp.any() else float("nan"),
            "children_mean_spawning": float(s["children"][sp].mean()) if sp.any() else float("nan"),
            "max_live_median_spawning": float(np.median(s["max_live"][sp])) if sp.any() else float("nan"),
            "child_calls_median": float(np.median(s["c_calls"])) if len(s["c_calls"]) else float("nan"),
            "child_duration_median": float(np.median(s["c_duration_s"])) if len(s["c_duration_s"]) else float("nan")}


def compare(a: dict, b: dict) -> dict:
    """Distances between two summaries (same definitions for real-vs-real and real-vs-sampled).
    *_abs = absolute difference of a share; *_w1log = Wasserstein-1 on log (log1p for counts that
    can be 0), i.e. roughly a mean relative error; max_live_w1 is in children."""
    sa, sb = _stats(a), _stats(b)
    spa, spb = a["children"] > 0, b["children"] > 0
    lg = lambda x: np.log(np.maximum(np.asarray(x, float), 1e-9))
    return {"spawn_share_abs": abs(sa["spawn_share"] - sb["spawn_share"]),
            "children_w1log": w1(np.log1p(a["children"]), np.log1p(b["children"])),
            "children_spawning_w1log": w1(lg(a["children"][spa]), lg(b["children"][spb])),
            "max_live_w1": w1(a["max_live"], b["max_live"]),
            "multi_live_share_abs": abs(sa["multi_live_share"] - sb["multi_live_share"]),
            "sibling_call_share_abs": abs(sa["sibling_call_share"] - sb["sibling_call_share"]),
            "parent_calls_while_child_abs": abs(sa["parent_calls_while_child"] - sb["parent_calls_while_child"]),
            "subagent_call_share_abs": abs(sa["subagent_call_share"] - sb["subagent_call_share"]),
            "child_calls_w1log": w1(lg(a["c_calls"]), lg(b["c_calls"])),
            "child_duration_w1log": w1(lg(a["c_duration_s"]), lg(b["c_duration_s"])),
            "child_in_med_w1log": w1(lg(a["c_in_med"]), lg(b["c_in_med"])),
            "child_in_first_w1log": w1(lg(a["c_in_first"]), lg(b["c_in_first"])),
            "child_out_med_w1log": w1(lg(a["c_out_med"]), lg(b["c_out_med"]))}
