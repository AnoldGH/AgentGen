"""Fidelity metrics for the Section 3 ladder.

Cache model. TraceLab has no hash ids, so every trace (real or generated) gets
per-session prefix chains with the same LOGICAL reuse rule as
``agentgen.cachesim`` synth="logical" (``common.prepare_real``): the whole previous
prompt is reused when the context grows, the reported reuse when it shrinks. TTL
age is the END-to-START idle gap (cachesim refresh="end"). On chain-structured sessions in session scope, a block-level
TTL/infinite simulation reduces to a closed form: request k hits
min(floor(prefix_k/B), ceil(in_{k-1}/B)) blocks if its start-to-start gap is at
most the TTL, and 0 otherwise. The newest block owner is always request k-1, and
it shares the longest prefix with k. ``chain_hits`` implements that form, and
``tests`` checks it against a naive block simulator. It matches TraceLab's own
"idealized rule" (07_PrefixCache.tex). When ``agentgen.cachesim`` exists,
``cross_check_core`` compares the two on a sample.

Global capacity (where cross-session concurrency, and so the timeline, matters):
``lru_session_hits`` keeps whole session contexts in an LRU of C tokens. For
prefix chains, block-level LRU evicts a session's blocks together (they share a
last-access time), so session granularity is a close approximation.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from agentgen.gen.common import prepare_real

BLOCK = 64
TTLS_MIN = [1, 5, 10, 60]
GAP_BINS = [0, 1, 30, 120, 600, 3600, np.inf]  # Copilot Fig. turn-idle buckets
GAP_LABELS = ["<1s", "1-30s", "30s-2m", "2-10m", "10m-1h", ">1h"]
MAX_POS = 10


# ------------------------------------------------------------------ preparation
def prep(df: pd.DataFrame) -> pd.DataFrame:
    d = prepare_real(df)
    prev_in = d["in_tokens"].shift().where(~d["first"], 0)
    blocks_prev = np.ceil(prev_in / BLOCK)
    d["reuse_blocks"] = np.minimum(np.floor(d["prefix"] / BLOCK), blocks_prev).where(~d["first"], 0)
    d["reuse_tok"] = np.minimum(d["reuse_blocks"] * BLOCK, d["in_tokens"])
    tcol = "t_abs" if d["t_abs"].notna().all() else "t_rel"
    d["_t"] = d[tcol].astype(float)
    return d


# ----------------------------------------------------------------- cache models
def chain_hits(d: pd.DataFrame, ttl_s: float | None) -> np.ndarray:
    """Hit tokens per request, session scope, TTL (None = infinite)."""
    h = d["reuse_tok"].to_numpy(float)
    if ttl_s is None:
        return h
    return np.where(d["gap"].to_numpy(float) <= ttl_s, h, 0.0)


def lru_session_hits(d: pd.DataFrame, capacity_tokens: float) -> np.ndarray:
    o = np.argsort(d["_t"].to_numpy(), kind="stable")
    sess = d["session_id"].to_numpy()[o]
    reuse = d["reuse_tok"].to_numpy(float)[o]
    size = (np.ceil(d["in_tokens"].to_numpy(float) / BLOCK) * BLOCK)[o]
    cache: OrderedDict = OrderedDict()
    used = 0.0
    hits = np.zeros(len(o))
    for i in range(len(o)):
        s = sess[i]
        if s in cache:
            hits[i] = min(reuse[i], cache[s])
            used -= cache.pop(s)
        cache[s] = size[i]
        used += size[i]
        while used > capacity_tokens and len(cache) > 1:
            _, v = cache.popitem(last=False)
            used -= v
    out = np.empty_like(hits)
    out[o] = hits
    return out


def ratio(d, hits) -> float:
    return float(np.sum(hits) / max(d["in_tokens"].sum(), 1))


def hit_by_position(d, hits, max_pos=MAX_POS) -> np.ndarray:
    pos = np.minimum(d["step_pos"].to_numpy(), max_pos)
    inn = d["in_tokens"].to_numpy(float)
    return np.array([hits[pos == p].sum() / max(inn[pos == p].sum(), 1) if (pos == p).any() else np.nan
                     for p in range(1, max_pos + 1)])


def hit_vs_gap(d, hits) -> np.ndarray:
    m = ~d["first"].to_numpy()
    g = d["gap"].to_numpy()[m]
    hr = hits[m] / np.maximum(d["in_tokens"].to_numpy(float)[m], 1)
    b = np.digitize(g, GAP_BINS[1:-1])
    return np.array([np.median(hr[b == i]) if (b == i).any() else np.nan for i in range(len(GAP_LABELS))])


# ----------------------------------------------------------- population metrics
def active_sessions(d, t0, duration_s, bin_s=3600.0) -> np.ndarray:
    g = d.groupby("session_id")["_t"].agg(["min", "max"])
    nb = int(np.ceil(duration_s / bin_s))
    a = np.clip(((g["min"] - t0) // bin_s).astype(int), 0, nb - 1)
    b = np.clip(((g["max"] - t0) // bin_s).astype(int), 0, nb - 1)
    cnt = np.zeros(nb + 1)
    np.add.at(cnt, a.to_numpy(), 1)
    np.add.at(cnt, b.to_numpy() + 1, -1)
    return np.cumsum(cnt)[:nb]


def dtw(x, y, band: int = 6) -> float:
    """Banded DTW (Sakoe-Chiba) between mean-normalised series, per-step average."""
    x = np.asarray(x, float) / max(np.mean(x), 1e-9)
    y = np.asarray(y, float) / max(np.mean(y), 1e-9)
    n, m = len(x), len(y)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(m, i + band)
        for j in range(lo, hi + 1):
            c = abs(x[i - 1] - y[j - 1])
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


def top_share(counts, q=0.05) -> float:
    c = np.sort(np.asarray(counts, float))[::-1]
    k = max(1, int(np.ceil(q * len(c))))
    return float(c[:k].sum() / max(c.sum(), 1))


def w1_log(a, b) -> float:
    a, b = np.log10(1 + np.asarray(a, float)), np.log10(1 + np.asarray(b, float))
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(wasserstein_distance(a, b))


# ------------------------------------------------------------------- summarise
def summarize(df: pd.DataFrame, t0: float, duration_s: float, lru_caps=(5e5, 2e6),
              has_sessions: bool = True) -> dict:
    """Everything the ladder needs about one trace (real or generated)."""
    d = prep(df)
    S = {"n_req": len(d), "n_sess": int(d["session_id"].nunique()),
         "in": d["in_tokens"].to_numpy(), "out": d["out_tokens"].to_numpy(),
         "gap": d.loc[~d["first"], "gap"].to_numpy()}
    S["hit_inf"] = ratio(d, chain_hits(d, None))
    for m in TTLS_MIN:
        S[f"hit_ttl{m}"] = ratio(d, chain_hits(d, 60.0 * m))
    h5 = chain_hits(d, 300.0)
    S["hit_by_pos"] = hit_by_position(d, h5)
    S["hit_by_pos_inf"] = hit_by_position(d, chain_hits(d, None))
    S["hit_vs_gap"] = hit_vs_gap(d, h5)
    for c in lru_caps:
        S[f"hit_lru{int(c/1e3)}k"] = ratio(d, lru_session_hits(d, c))
    S["active"] = active_sessions(d, t0, duration_s)
    S["top5_sess"] = top_share(d.groupby("session_id").size()) if has_sessions else np.nan
    S["top10_user"] = top_share(d.groupby("client_id").size(), 0.10)
    intra = d.loc[~d["turn_start"], "gap"]
    cross = d.loc[d["turn_start"] & ~d["first"], "gap"]
    S["gap_intra_p50"], S["gap_intra_p95"] = (np.percentile(intra, [50, 95]) if len(intra) else (np.nan, np.nan))
    S["gap_cross_p50"], S["gap_cross_p95"] = (np.percentile(cross, [50, 95]) if len(cross) else (np.nan, np.nan))
    comp = d.groupby("session_id")["compaction"].any()
    tok = d.groupby("session_id")["in_tokens"].sum()
    S["compact_sess_share"] = float(comp.mean())
    S["compact_tok_share"] = float(tok[comp].sum() / max(tok.sum(), 1))
    S["turns_per_sess_med"] = float(d.groupby("session_id")["turn_start"].sum().median())
    S["calls_per_turn_mean"] = float(d.groupby(d["turn_start"].cumsum()).size().mean())
    return S


def compare(R: dict, G: dict) -> dict:
    """Errors of generated summary G against real summary R (lower is better)."""
    e = {"W_in": w1_log(R["in"], G["in"]), "W_out": w1_log(R["out"], G["out"]),
         "W_gap": w1_log(R["gap"], G["gap"])}
    for m in TTLS_MIN:
        e[f"dHit_ttl{m}"] = abs(G[f"hit_ttl{m}"] - R[f"hit_ttl{m}"])
    e["dHit_ttl_mean"] = float(np.mean([e[f"dHit_ttl{m}"] for m in TTLS_MIN]))
    for k in [k for k in R if k.startswith("hit_lru")]:
        e["d" + k] = abs(G[k] - R[k])
    e["dHit_lru_mean"] = float(np.nanmean([e["d" + k] for k in R if k.startswith("hit_lru")]))
    e["HitGap_MAE"] = float(np.nanmean(np.abs(G["hit_vs_gap"] - R["hit_vs_gap"])))
    e["HitPos_MAE"] = float(np.nanmean(np.abs(G["hit_by_pos"] - R["hit_by_pos"])))
    e["DTW_active"] = dtw(R["active"], G["active"])
    e["dTop5_sess"] = abs(G["top5_sess"] - R["top5_sess"])
    e["dTop10_user"] = abs(G["top10_user"] - R["top10_user"])
    return e


# ---------------------------------------------------------------- core adapter
def cross_check_core(df: pd.DataFrame, ttls_s=(60.0, 300.0, 3600.0)):
    """Compare chain_hits with agentgen.cachesim (synth="logical", refresh="end") on df.

    Returns {ttl: (ours, core)} token-weighted hit ratios, or None if the core sim is absent.
    """
    try:
        from agentgen import cachesim  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    d = prep(df)
    out = {}
    for ttl in ttls_s:
        res = cachesim.simulate(df, mode="ttl", ttl_s=ttl, scope="session", block_size=BLOCK, synth="logical")
        out[ttl] = (ratio(d, chain_hits(d, ttl)), float(res["hit_tokens"].sum() / max(df["in_tokens"].sum(), 1)))
    return out
