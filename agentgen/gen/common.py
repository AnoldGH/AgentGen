"""Shared helpers for the AgentGen prototype generators (G1-G5).

* ``SCHEMA_COLUMNS`` mirrors the unified per-request schema in CONTRACT.md, so
  every generator output can go straight into ``agentgen.cachesim`` and
  ``agentgen.metrics``.
* ``Dist`` is a small, YAML-serialisable distribution object. Every fitted
  quantity in ``archetypes.yaml`` is a ``Dist`` that records its family,
  parameters, sample size, and goodness of fit, so every assumption can be
  audited.
* ``prepare_real`` derives the per-row quantities the fitters need (turn start,
  gap, reused prefix, compaction flag) from a unified-schema frame.
* ``iter_prefix_chains`` builds per-session KV-block hash chains from
  (in_tokens, new_tokens). It is a generator, so a Mooncake writer can stream
  traces whose full hash lists would not fit in memory.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

SCHEMA_COLUMNS = [
    "source", "client_id", "session_id", "parent_session_id", "req_idx", "turn_idx",
    "kind", "t_abs", "t_rel", "in_tokens", "new_tokens", "cached_tokens_reported",
    "out_tokens", "hash_ids", "block_size", "gap_before_s", "tool_names",
    "tool_latency_s", "is_error",
]
EXTRA_COLUMNS = ["latency_s"]  # optional schema extension (agentgen/schema.py)
KINDS = {"user", "tool_result", "subagent", "compaction", "unknown"}

# Heuristic for marking compaction when a source has no explicit "compaction" kind:
# the context shrinks below COMPACT_DROP x the previous context, and the previous
# context was at least COMPACT_MIN_CTX tokens.
COMPACT_DROP = 0.5
COMPACT_MIN_CTX = 20_000

_QLEVELS = np.unique(np.concatenate([
    np.linspace(0.0, 1.0, 201), [0.995, 0.998, 0.999, 0.9995, 0.9999]]))
_EPS = 1e-3


# --------------------------------------------------------------------------- Dist
@dataclass
class Dist:
    """A fitted 1-D distribution.

    family: lognormal | empirical | nbinom | geometric | const
    For count families, ``shift`` is added to every sample (e.g. turns >= 1).
    ``empirical`` keeps an inverse-CDF table (levels ``q``, values ``x``) and
    interpolates it in log(x + eps) space.
    """
    family: str
    params: dict = field(default_factory=dict)
    n: int = 0
    gof: dict = field(default_factory=dict)

    def sample(self, rng: np.random.Generator, size=None):
        f, p = self.family, self.params
        if f == "const":
            return np.full(size, p["value"]) if size is not None else p["value"]
        if f == "lognormal":
            return rng.lognormal(p["mu"], p["sigma"], size)
        if f == "empirical":
            q = np.asarray(p["q"])
            lx = np.log(np.asarray(p["x"]) + _EPS)
            u = rng.random(size)
            return np.maximum(np.exp(np.interp(u, q, lx)) - _EPS, 0.0)
        if f == "geometric":  # support {0,1,...} + shift
            return rng.geometric(p["p"], size) - 1 + p.get("shift", 0)
        if f == "nbinom":
            return rng.negative_binomial(p["r"], p["p"], size) + p.get("shift", 0)
        raise ValueError(f"unknown family {f}")

    def median(self) -> float:
        rng = np.random.default_rng(0)
        return float(np.median(self.sample(rng, 4001)))

    def to_dict(self) -> dict:
        def clean(v):
            if isinstance(v, (np.floating, float)):
                return float(round(float(v), 6))
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (list, tuple, np.ndarray)):
                return [clean(x) for x in v]
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            return v
        return {"family": self.family, "params": clean(self.params), "n": int(self.n),
                "gof": clean(self.gof)}

    @staticmethod
    def from_dict(d: dict) -> "Dist":
        return Dist(d["family"], d.get("params", {}), d.get("n", 0), d.get("gof", {}))


def fit_continuous(x, *, ks_tol: float = 0.05, min_n: int = 20,
                   default: float | None = None) -> Dist:
    """Fit a non-negative continuous quantity.

    Tries a log-normal (log-moment fit). If its KS statistic exceeds ``ks_tol``
    (large-n p-values are meaningless, so we threshold the statistic itself), the
    empirical inverse CDF is kept instead. Both KS values are recorded.
    """
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    x = x[np.isfinite(x) & (x >= 0)]
    if len(x) == 0:
        return Dist("const", {"value": float(default or 0.0)}, 0, {"note": "no data"})
    if len(x) < min_n:
        return Dist("empirical", {"q": _QLEVELS.tolist(),
                                  "x": np.quantile(x, _QLEVELS).tolist()},
                    len(x), {"note": f"n<{min_n}, empirical"})
    from scipy import stats
    lx = np.log(np.maximum(x, _EPS))
    mu, sigma = float(lx.mean()), float(max(lx.std(), 1e-6))
    ks_ln = float(stats.kstest(lx, "norm", args=(mu, sigma)).statistic)
    if ks_ln <= ks_tol:
        return Dist("lognormal", {"mu": mu, "sigma": sigma}, len(x), {"ks_lognormal": ks_ln})
    return Dist("empirical", {"q": _QLEVELS.tolist(), "x": np.quantile(x, _QLEVELS).tolist()},
                len(x), {"ks_lognormal": ks_ln, "chosen": "empirical (lognormal KS too high)"})


def fit_count(n, shift: int = 1) -> Dist:
    """Fit counts >= shift with geometric vs negative binomial (MoM), pick by AIC."""
    from scipy import stats
    n = np.asarray(pd.Series(n).dropna(), dtype=float)
    m = n[n >= shift] - shift
    if len(m) == 0:
        return Dist("const", {"value": shift}, 0, {"note": "no data"})
    mean, var = float(m.mean()), float(m.var())
    if mean <= 0:
        return Dist("const", {"value": shift}, len(m), {"note": "all equal to shift"})
    pg = 1.0 / (1.0 + mean)
    ll_geo = float(stats.geom.logpmf(m + 1, pg).sum())
    aic_geo = 2 * 1 - 2 * ll_geo
    gof = {"aic_geometric": aic_geo, "mean": mean + shift, "var": var}
    if var > mean * 1.05:
        r = mean ** 2 / (var - mean)
        p = r / (r + mean)
        ll_nb = float(stats.nbinom.logpmf(m, r, p).sum())
        aic_nb = 2 * 2 - 2 * ll_nb
        gof["aic_nbinom"] = aic_nb
        if aic_nb < aic_geo:
            return Dist("nbinom", {"r": r, "p": p, "shift": shift}, len(m), gof)
    return Dist("geometric", {"p": pg, "shift": shift}, len(m), gof)


# ----------------------------------------------------------------- real-data prep
def prepare_real(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy of a unified-schema frame with derived columns.

    Added columns (all per row, within a session ordered by req_idx):
      first        first request of the session
      turn_start   first request of a turn (first row, or turn_idx changed)
      turn_last    last request of its turn
      step_pos     1-based position of the request inside its turn
      gap          idle gap = gap_before_s (END of previous request -> START of this
                   one, CONTRACT/STATUS convention). If null: t - (t_prev + latency_prev),
                   else start-to-start difference. Clipped at 0.
      latency      latency_s if present (request start -> end), else 0
      prefix       LOGICAL reuse, same rule as agentgen.cachesim synth="logical":
                   in_prev if in >= in_prev (append-only growth), else
                   min(reported reuse, in) (context shrank: compaction / edit).
                   reported reuse = cached_tokens_reported, else in - new_tokens.
                   0 for the first request. This is what a never-evicting cache sees.
      new_tokens   OVERWRITTEN with in - prefix (logical growth). The reported value,
                   which counts deployed-cache misses as new, is kept in new_reported.
      reuse        prefix / (in_prev + out_prev), clipped to [0, 1]
      compaction   kind == 'compaction', or (heuristic; no source labels compaction)
                   a context drop below COMPACT_DROP x the previous context when that
                   context was >= COMPACT_MIN_CTX tokens.
    """
    d = df.sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True).copy()
    s = d["session_id"]
    d["first"] = s.ne(s.shift())
    tid = d["turn_idx"].fillna(-1) if "turn_idx" in d else pd.Series(0, index=d.index)
    d["turn_start"] = d["first"] | tid.ne(tid.shift())
    d["turn_last"] = d["turn_start"].shift(-1, fill_value=True)
    grp = d["turn_start"].cumsum()
    d["step_pos"] = d.groupby(grp).cumcount() + 1
    tcol = "t_abs" if "t_abs" in d and d["t_abs"].notna().all() else "t_rel"
    lat = d["latency_s"].astype(float).fillna(0.0).clip(lower=0) if "latency_s" in d         else pd.Series(0.0, index=d.index)
    d["latency"] = lat
    gap_t = d[tcol].astype(float) - (d[tcol].astype(float).shift() + lat.shift())
    gap = d["gap_before_s"].astype(float) if "gap_before_s" in d else pd.Series(np.nan, index=d.index)
    gap = gap.where(gap.notna(), gap_t)
    d["gap"] = np.where(d["first"], 0.0, gap.clip(lower=0).fillna(0.0))
    inn = d["in_tokens"].astype(float)
    in_prev = inn.shift().where(~d["first"])
    out_prev = d["out_tokens"].astype(float).shift().where(~d["first"]).fillna(0)
    rep = d["cached_tokens_reported"].astype(float) if "cached_tokens_reported" in d         else pd.Series(np.nan, index=d.index)
    if "new_tokens" in d:
        rep = rep.where(rep.notna(), inn - d["new_tokens"].astype(float))
    rep = rep.fillna(0.0)
    d["new_reported"] = d["new_tokens"] if "new_tokens" in d else np.nan
    prefix = np.where(inn >= in_prev, in_prev, np.minimum(rep, inn))
    d["prefix"] = np.where(d["first"], 0.0, prefix)
    d["new_tokens"] = (inn - d["prefix"]).clip(lower=0)
    base = (in_prev + out_prev).replace(0, np.nan)
    d["reuse"] = (d["prefix"] / base).clip(0, 1)
    kind_c = d["kind"].eq("compaction") if "kind" in d else False
    drop = (~d["first"]) & (inn < COMPACT_DROP * in_prev) & (in_prev >= COMPACT_MIN_CTX)
    d["compaction"] = (kind_c | drop).fillna(False).astype(bool)
    return d


# ------------------------------------------------------------------ prefix chains
def iter_prefix_chains(df: pd.DataFrame, block_size: int = 64,
                       start_id: int = 0) -> Iterator[list[int]]:
    """Yield one hash-id list per row (rows must be ordered by session, req_idx).

    Chain rule (same idea as AIPerf's TraceLab loader): request k keeps the first
    floor(prefix_k / block_size) blocks of request k-1's chain, capped at that
    chain's length, and appends fresh, globally unique ids up to
    ceil(in_k / block_size) blocks. The first request of a session (and a
    compaction with prefix 0) starts a fresh chain. No ids are shared across
    sessions.
    """
    nxt = start_id
    chain = np.empty(0, dtype=np.int64)
    prev_sess = object()
    sess = df["session_id"].to_numpy()
    ins = df["in_tokens"].to_numpy(dtype=float)
    new = df["new_tokens"].to_numpy(dtype=float)
    for i in range(len(df)):
        n_blocks = max(1, math.ceil(ins[i] / block_size))
        if sess[i] != prev_sess:
            keep = 0
            prev_sess = sess[i]
        else:
            keep = min(len(chain), int((ins[i] - new[i]) // block_size), n_blocks)
        fresh = n_blocks - keep
        chain = np.concatenate([chain[:keep], np.arange(nxt, nxt + fresh, dtype=np.int64)])
        nxt += fresh
        yield chain.tolist()


def attach_hash_ids(df: pd.DataFrame, block_size: int = 64) -> pd.DataFrame:
    """Materialise hash_ids for a (small) frame. Use iter_prefix_chains to stream big ones."""
    d = df.sort_values(["session_id", "req_idx"]).reset_index(drop=True).copy()
    d["hash_ids"] = list(iter_prefix_chains(d, block_size))
    d["block_size"] = block_size
    return d


def empty_unified() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in SCHEMA_COLUMNS})


def finalize(rows: list[dict] | pd.DataFrame, source: str) -> pd.DataFrame:
    """Coerce generator output to the unified schema (column order, dtypes, nulls)."""
    d = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows.copy()
    d["source"] = source
    for c in SCHEMA_COLUMNS:
        if c not in d:
            d[c] = None
    d = d[SCHEMA_COLUMNS + [c for c in EXTRA_COLUMNS if c in d]]
    for c in ("in_tokens", "new_tokens", "out_tokens", "req_idx", "turn_idx"):
        d[c] = pd.to_numeric(d[c]).round().astype("int64")
    for c in ("t_abs", "t_rel", "gap_before_s"):
        d[c] = pd.to_numeric(d[c]).astype(float)
    return d.sort_values(["t_abs", "session_id", "req_idx"]).reset_index(drop=True)
