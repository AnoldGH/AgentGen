"""Shared helpers for Section 2 (ServeGen gap) experiments.

Everything here operates on the unified per-request schema (CONTRACT.md).

Cache simulation and window metrics are owned by the core agent
(`agentgen.cachesim`, `agentgen.metrics`).  Until those land we use the small
local fallbacks below, which implement the *same* contract signature.  Every
result produced through a fallback is tagged (`USING_FALLBACK_CACHESIM`) so
nothing computed with it is silently reported as a core-simulator number.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SERVEGEN_DIR = ROOT / "third_party" / "ServeGen"
SERVEGEN_COMMIT = "d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b"
REPORT_DIR = ROOT / "report"
OUT_DIR = ROOT / "experiments" / "s2" / "out"
BLOCK_SIZE = 64

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_COLS = [
    "source", "client_id", "session_id", "parent_session_id", "req_idx", "turn_idx",
    "kind", "t_abs", "t_rel", "in_tokens", "new_tokens", "cached_tokens_reported",
    "out_tokens", "hash_ids", "block_size", "gap_before_s", "tool_names",
    "tool_latency_s", "is_error",
]


def empty_schema_frame(n: int) -> pd.DataFrame:
    """All-null frame with the unified columns (callers fill what they know)."""
    df = pd.DataFrame({c: pd.Series([None] * n, dtype=object) for c in SCHEMA_COLS})
    return df


def import_servegen():
    """Import upstream ServeGen from third_party (pinned commit)."""
    p = str(SERVEGEN_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    import servegen  # noqa: F401
    from servegen import Category, Client, ClientPool, generate_workload
    return Category, Client, ClientPool, generate_workload


# ---------------------------------------------------------------------------
# Cache simulator: prefer core, fall back to local implementation.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - depends on the core agent's progress
    from agentgen import cachesim as _core_cachesim  # type: ignore
    _HAS_CORE = hasattr(_core_cachesim, "simulate")
except Exception:  # noqa: BLE001
    _core_cachesim = None
    _HAS_CORE = False

USING_FALLBACK_CACHESIM = not _HAS_CORE


def _fallback_synthesize_hash_ids(df: pd.DataFrame, block_size: int = BLOCK_SIZE) -> pd.DataFrame:
    """Per-session prefix chains for rows without hash_ids.

    Assumption (same as AIPerf's TraceLab loader): within a session, request k
    re-uses the first `in_tokens - new_tokens` tokens of request k-1's context
    (prefix), and the remainder is fresh content.  Blocks are 64-token; ids are
    globally unique per session so sessions never share cache.
    """
    df = df.copy()
    need = df["hash_ids"].isna() if "hash_ids" in df else pd.Series(True, index=df.index)
    if not need.any():
        return df
    next_id = [1 << 40]
    out = {}
    sub = df[need].sort_values(["session_id", "req_idx"] if "req_idx" in df else ["session_id", "t_abs"])
    for _, g in sub.groupby("session_id", sort=False):
        prev: list[int] = []
        for idx, r in g.iterrows():
            nb = int(np.ceil(max(float(r["in_tokens"]), 1) / block_size))
            new = r.get("new_tokens")
            if new is None or (isinstance(new, float) and np.isnan(new)):
                pref_tok = 0
            else:
                pref_tok = max(float(r["in_tokens"]) - float(new), 0.0)
            pb = min(int(pref_tok // block_size), len(prev), nb)
            ids = prev[:pb] + list(range(next_id[0], next_id[0] + nb - pb))
            next_id[0] += nb - pb
            out[idx] = ids
            prev = ids
    df.loc[list(out.keys()), "hash_ids"] = pd.Series(out, dtype=object)
    df.loc[list(out.keys()), "block_size"] = block_size
    return df


def _fallback_simulate(df, mode="infinite", capacity_blocks=None, ttl_s=None,
                       scope="session", block_size=BLOCK_SIZE):
    """Block-level prefix cache (infinite / TTL; LRU not needed for S2).

    Prefix semantics: a request hits block i only if blocks 0..i are all cached
    (vLLM/SGLang-style prefix matching).  TTL is measured from the last access
    of a block.  Requests are processed in arrival order (`t_abs`).

    Speed: every request touches all of its blocks, so along any request's id
    list the last-access time is non-increasing for prefix-structured chains;
    hence "cached" is monotone along the list and the hit length is found by
    binary search (exact for prefix chains, an approximation otherwise).
    """
    if mode == "lru":
        raise NotImplementedError("fallback cachesim implements infinite/ttl only")
    d = df.sort_values("t_abs", kind="stable")
    ttl = float("inf") if mode != "ttl" else float(ttl_s)
    stores: dict = {}
    hit = {}
    tot = {}
    sess = d["session_id"].to_numpy() if scope == "session" else np.zeros(len(d))
    for idx, ids, t, s in zip(d.index, d["hash_ids"].to_numpy(), d["t_abs"].to_numpy(float), sess):
        if ids is None or len(ids) == 0:
            hit[idx] = 0; tot[idx] = 0
            continue
        st = stores.get(s)
        if st is None:
            st = stores[s] = {}
        ids = list(ids)

        def ok(i):
            ts = st.get(ids[i])
            return ts is not None and t - ts <= ttl
        lo, hi = 0, len(ids)  # find first index that is NOT cached
        while lo < hi:
            mid = (lo + hi) // 2
            if ok(mid):
                lo = mid + 1
            else:
                hi = mid
        hit[idx] = lo
        tot[idx] = len(ids)
        st.update(dict.fromkeys(ids, t))
    res = pd.DataFrame({"hit_blocks": pd.Series(hit), "total_blocks": pd.Series(tot)}).reindex(df.index)
    res["hit_tokens"] = np.minimum(res["hit_blocks"].to_numpy(float) * block_size,
                                   df["in_tokens"].to_numpy(float))
    return res


def simulate(df, synth=None, **kw):
    """Core simulator if available.  S2 always uses refresh="start" (TTL age measured
    from the previous request's *arrival*) so that real and ServeGen workloads, the
    latter having no latencies, are judged by the same rule.  `synth="logical"`
    generates TraceLab prefix chains on the fly (core only)."""
    if _HAS_CORE:
        return _core_cachesim.simulate(df, refresh="start", synth=synth, **kw)
    if synth is not None:
        df = _fallback_synthesize_hash_ids(df)
    return _fallback_simulate(df, **kw)


def synthesize_hash_ids(df, block_size=BLOCK_SIZE):
    if _HAS_CORE and hasattr(_core_cachesim, "synthesize_hash_ids"):
        return _core_cachesim.synthesize_hash_ids(df)
    return _fallback_synthesize_hash_ids(df, block_size)


def token_hit_ratio(df: pd.DataFrame, sim: pd.DataFrame) -> float:
    tot = df["in_tokens"].astype(float).sum()
    return float(sim["hit_tokens"].sum() / tot) if tot > 0 else float("nan")


# ---------------------------------------------------------------------------
# Window metrics (same definitions as ServeGen §3.1: CV of IATs in a window).
# ---------------------------------------------------------------------------
def ks_1samp_stat(x, cdf) -> float:
    """KS statistic only.  (scipy's kstest p-value path, kolmogn, crashes with a
    DLL fault (0xc06d007e) in this conda env, and we only need the statistic.)"""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    F = cdf(x)
    return float(max((np.arange(1, n + 1) / n - F).max(), (F - np.arange(n) / n).max()))


def ks_2samp_stat(a, b) -> float:
    a = np.sort(np.asarray(a, float)); b = np.sort(np.asarray(b, float))
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    allv = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, allv, side="right") / len(a)
                        - np.searchsorted(b, allv, side="right") / len(b)).max())


def window_rate_cv(t: np.ndarray, window: float = 600.0, t0: float | None = None,
                   duration: float | None = None, min_req: int = 3):
    t = np.sort(np.asarray(t, dtype=float))
    t0 = t[0] if t0 is None else t0
    duration = (t[-1] - t0 + 1e-9) if duration is None else duration
    nw = int(np.ceil(duration / window))
    idx = np.clip(((t - t0) // window).astype(int), 0, nw - 1)
    counts = np.bincount(idx, minlength=nw)
    cvs = np.full(nw, np.nan)
    for w in np.nonzero(counts >= min_req)[0]:
        iat = np.diff(t[idx == w])
        if iat.mean() > 0:
            cvs[w] = iat.std() / iat.mean()
    return counts / window, cvs


def add_session_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Fill req_idx / t_rel / gap_before_s from (session_id, t_abs) when missing."""
    df = df.sort_values(["session_id", "t_abs"], kind="stable").copy()
    g = df.groupby("session_id", sort=False)
    if df["req_idx"].isna().any():
        df["req_idx"] = g.cumcount()
    t = df["t_abs"].astype(float)
    if df["t_rel"].isna().any():
        df["t_rel"] = t - g["t_abs"].transform("min").astype(float)
    if df["gap_before_s"].isna().all():
        df["gap_before_s"] = t - g["t_abs"].shift(1).astype(float)
    return df.sort_values("t_abs", kind="stable")


def active_sessions(df: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """# sessions whose [first request, last request] interval covers each grid time."""
    s = df.groupby("session_id")["t_abs"].agg(["min", "max"])
    starts = np.sort(s["min"].to_numpy(float))
    ends = np.sort(s["max"].to_numpy(float))
    return np.searchsorted(starts, grid, side="right") - np.searchsorted(ends, grid, side="left")


def lag1_autocorr_within_session(df: pd.DataFrame, col: str = "in_tokens") -> float:
    """Pooled lag-1 correlation of `col` between consecutive requests of a session."""
    d = df.sort_values(["session_id", "t_abs"])
    x = d[col].astype(float).to_numpy()
    same = (d["session_id"].to_numpy()[1:] == d["session_id"].to_numpy()[:-1])
    a, b = x[:-1][same], x[1:][same]
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def frac_growing(df: pd.DataFrame, col: str = "in_tokens") -> float:
    d = df.sort_values(["session_id", "t_abs"])
    x = d[col].astype(float).to_numpy()
    same = (d["session_id"].to_numpy()[1:] == d["session_id"].to_numpy()[:-1])
    if same.sum() == 0:
        return float("nan")
    return float((x[1:][same] >= x[:-1][same]).mean())
