"""Phi as a measurement function: per-session features, Level 1/2 metrics, anchors, decision rule.

Everything here runs on the unified per-request DataFrame (the columnar path). Functions that
take ``df`` also accept a ``list[Session]`` and convert it once with ``types.to_unified``.

Conventions (shared by features and metrics; real and synthetic go through the same code)
-----------------------------------------------------------------------------------------
* Rows are prepared by ``agentgen.gen.common.prepare_real`` (frozen): turn starts (turn_idx
  changes), idle ``gap`` (= gap_before_s, END of previous call -> START of this one, clipped at
  0), LOGICAL prefix reuse (whole previous prompt when the prompt grew, else the reported reuse:
  the rule of ``cachesim`` synth="logical"), and ``new_tokens`` overwritten by in - prefix.
* COMPACTION HEURISTIC. No trace labels compaction. A call is flagged as following a compaction
  when its prompt is below ``COMPACT_DROP`` (50%) of the previous call's prompt in the same
  session and that previous prompt had at least ``COMPACT_MIN_CTX`` (20,000) tokens, or when its
  kind is "compaction". The 20K guard is inherited from ``prepare_real`` so that fitters and
  metrics agree; on TraceLab it removes 16 of 4,928 events. On TraceLab the heuristic flags 9.8%
  of sessions with a median drop of 85%. It cannot tell a compaction from any other context
  rewrite (clear, branch, subagent return in the same session id).
* TURNS. A turn starts at the first call and wherever turn_idx changes. A session whose turn_idx
  is null on every row has no turn information (Weka): ``turns``, ``tool_wait_med_s`` and
  ``human_pause_med_s`` are NaN for it.
* NaN policy. Features a source cannot provide are NaN. Consumers in this module: marginal W1
  metrics drop NaN on each side (NaN if a side has no value left); the joint metric uses complete
  rows only; novelty replaces NaN by the training mean of the transformed feature and adds a 0/1
  missing-indicator dimension per feature that has NaN in training.

Second metric set (added after W2-W5; names in ``METRICS``, nothing above was redefined)
-------------------------------------------------------------------------------------
* ROOT SCOPE. Hash ids are numbered per ROOT session: a root and its subagent children share one
  namespace, and siblings share prefix blocks. ``hit_root_*`` simulate one cache per root
  (``root_scope_pass``: one pass over the ids gives unbounded and every TTL; tests check it
  against ``cachesim.simulate(scope="root")``). A frame without hash ids has per-session
  logical chains, for which root scope equals session scope, so the closed form is used. The
  metrics are reported only when the REFERENCE set has parent links.
* KV FOOTPRINT FROM BLOCKS. ``kv_blocks_ttl5`` / ``kv_blocks_session`` count DISTINCT resident
  blocks over time per root, from hash ids when every row has them, else from the logical chain
  (``kv_blocks``). Unlike ``kv_ttl5`` / ``kv_session`` (sizes of the live chain per session) they
  see blocks shared between sessions of a root, side calls with their own prefix, and blocks
  orphaned by a rewrite or compaction. TTL version: a block is resident while a request that
  holds it runs and for min(time to its next touch, 5 min) after each touch. Session version:
  from the start of the first request that holds it to the end of the root's last request.
* CALL STRUCTURE (sizes only, so every source has it). A REWRITE is a non-first call whose prompt
  is shorter than the previous one without being flagged as a compaction. A ZERO-NEW call is a
  non-first call with no logical new tokens. A SIDE call (``fill.call_types``) has a prompt under
  min(``SIDE_TOKENS``, a quarter of the session's largest prompt). Residuals for the lag-1
  metrics are log10(1+x) minus log10(1+session median): new tokens over consecutive non-first
  calls, tool wait over consecutive calls inside a turn.
* FAN-OUT, when the reference set has parent links (Weka). A synthetic set without any parent
  link is charged as "no session spawns" (share 0, zero children) instead of NaN. Sibling and
  parent overlap come from ``fanout.extract``; peak in-flight requests per root is an interval
  sweep of [start, start + latency) over ALL rows of the root (STATUS.md, weka_full).

Feature vector x_s: ``FEATURES`` (order fixed)
----------------------------------------------
turns              number of turns (NaN without turn information)
calls              number of LLM calls
duration_s         first call start -> last call end (t_rel + latency_s)
new_tokens_med     median logical new tokens over non-first calls (NaN for 1-call sessions)
first_prompt       in_tokens of the first call
out_tokens_med     median out_tokens
tool_wait_med_s    median idle gap before calls inside a turn (NaN if none)
human_pause_med_s  median idle gap before turn-opening calls other than the first (NaN if none)
tool_share_<cat>   share of the session's tool-invoking calls whose DOMINANT tool category is
                   <cat> (agent, exec, edit, read, other; ``gen.archetypes.tool_category``).
                   Per call, not per tool invocation, so that a Session (one category per call)
                   and its source frame give the same value. NaN if no call invokes a tool.
compactions        number of calls flagged by the compaction heuristic
children           number of sessions whose parent_session_id is this session (NaN when the
                   frame has no parent links at all: only Weka has them)
max_live_children  maximum number of those children alive at once on the root clock
                   (t_root_rel; NaN without it or without parent links)
cacheable_share    token share of the session's prompts served by an unbounded per-session cache
                   (64-token blocks; logical chains, or real hash_ids when every row has them)
provider           0 = anthropic, 1 = openai (from ``model``, else a "claude:"/"codex:" session-id
                   prefix, else source == weka -> 0), NaN if unknown

Level 2 engines
---------------
``engine="closed"``: on chain-structured sessions in session scope the block simulation has a
closed form (hit_k = reused blocks of call k if the idle time since call k-1 ended is within the
TTL), identical to ``cachesim.simulate(synth="logical", scope="session", refresh="end")``; tests
check the identity. It makes a full TraceLab evaluation take seconds instead of ~40 s per
configuration. ``engine="cachesim"`` calls ``agentgen.cachesim`` (real hash_ids when every row
has them, else synth="logical"). ``engine="auto"`` picks cachesim iff hash_ids are present on
every row; ``compare`` forces ONE engine for both sides (cachesim if either side has hash_ids).

LRU needs cross-session contention, hence a start schedule, which is not ours to model. Both
sides are therefore placed on the same CANONICAL schedule: root sessions in a seeded random
order with Poisson starts (mean inter-arrival ``LRU_INTERARRIVAL_S``), children at their recorded
offset, one global LRU of ``LRU_CAPACITY_TOKENS``. Closed engine: session-granular LRU (a
session's chain shares one recency stamp; as ``experiments/s3/scoring.lru_session_hits``).
Because sessions last up to weeks, contention on such a schedule grows with its length, i.e.
with the number of sessions. The LRU hit ratio is therefore measured on ``LRU_REPS`` seeded
subsamples of ``LRU_SESSIONS`` root sessions (all of them if the set is smaller) and averaged,
which makes it comparable between sets of different size (e.g. train vs. held-out).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from ..gen.archetypes import TOOL_CATS
from ..gen.archetypes import tool_category as _tool_category
from ..gen.common import COMPACT_DROP, COMPACT_MIN_CTX, prepare_real

BLOCK = 64
TOOL_CATEGORIES = [*TOOL_CATS, "other"]
TOOL_SHARE = [f"tool_share_{c}" for c in TOOL_CATEGORIES]
FEATURES = ["turns", "calls", "duration_s", "new_tokens_med", "first_prompt", "out_tokens_med",
            "tool_wait_med_s", "human_pause_med_s", *TOOL_SHARE, "compactions", "children",
            "max_live_children", "cacheable_share", "provider"]
LINEAR_FEATURES = {*TOOL_SHARE, "cacheable_share"}      # shares in [0, 1]: compared on a linear scale
EXTRA = ["client_id", "parent_session_id", "calls_per_turn", "tokens_per_turn", "total_tokens",
         "kv_ttl5", "kv_session", "max_prompt"]
JOINT = ["turns", "calls", "tokens_per_turn"]
PROVIDER_CODES = {"anthropic": 0, "openai": 1}
PROVIDER_NAMES = {v: k for k, v in PROVIDER_CODES.items()}

TTLS_MIN = [1, 5, 10, 60]
GAP_BINS = [0, 1, 30, 120, 600, 3600, np.inf]
GAP_LABELS = ["<1s", "1-30s", "30s-2m", "2-10m", "10m-1h", ">1h"]
MAX_POS = 10
LRU_INTERARRIVAL_S = 60.0     # with 2M tokens: TraceLab hit 0.63, between no cache and unbounded (0.98)
LRU_CAPACITY_TOKENS = 2e6
LRU_SESSIONS = 1500
LRU_REPS = 3
KV_TTL_S = 300.0
SIDE_TOKENS = 8000            # = fill.SIDE_TOKENS (fill imports types, which imports this module)

_NUM = ["req_idx", "turn_idx", "t_abs", "t_rel", "in_tokens", "new_tokens", "cached_tokens_reported",
        "out_tokens", "gap_before_s", "latency_s", "t_root_rel"]


# ------------------------------------------------------------------------------ helpers
def tool_category(name: str) -> str:
    """Tool name -> category (frozen ``gen.archetypes.tool_category``); category names map to themselves."""
    return _tool_category(name)


def call_tool_category(tool_names) -> np.ndarray:
    """Dominant tool category per call (object array; None when the call invokes no tool).

    Ties are broken by the order of ``TOOL_CATEGORIES``.
    """
    vals = tool_names.to_numpy() if isinstance(tool_names, pd.Series) else np.asarray(tool_names, dtype=object)
    out = np.full(len(vals), None, dtype=object)
    cache: dict = {}
    rank = {c: i for i, c in enumerate(TOOL_CATEGORIES)}
    for i, v in enumerate(vals):
        if not isinstance(v, (list, tuple, np.ndarray)) or len(v) == 0:
            continue
        cnt: dict = {}
        for name in v:
            c = cache.get(name)
            if c is None:
                c = cache[name] = _tool_category(name)
            cnt[c] = cnt.get(c, 0) + 1
        out[i] = min(cnt, key=lambda c: (-cnt[c], rank[c]))
    return out


def compaction_flags(in_tokens, first, kind=None) -> np.ndarray:
    """The compaction heuristic on raw arrays (rows ordered by session, req_idx). See module docstring."""
    inn = np.asarray(in_tokens, dtype=float)
    first = np.asarray(first, dtype=bool)
    prev = np.where(first, np.nan, np.roll(inn, 1))
    with np.errstate(invalid="ignore"):
        flag = (~first) & (inn < COMPACT_DROP * prev) & (prev >= COMPACT_MIN_CTX)
    if kind is not None:
        flag = flag | (np.asarray(kind, dtype=object) == "compaction")
    return flag


def _as_frame(x) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x
    from .types import to_unified
    return to_unified(list(x), validate=False)


def _plain(df: pd.DataFrame) -> pd.DataFrame:
    """Numpy-dtype view of the columns the metrics need (nullable pandas dtypes -> float/object)."""
    out = {}
    for c in df.columns:
        if c in _NUM:
            out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        elif c in ("source", "client_id", "session_id", "parent_session_id", "kind", "model"):
            out[c] = df[c].astype(object).where(df[c].notna(), None).to_numpy()
        elif c in ("hash_ids", "tool_names"):
            out[c] = df[c].to_numpy()
    d = pd.DataFrame(out, index=df.index)
    for c in ("turn_idx", "gap_before_s", "latency_s", "cached_tokens_reported", "new_tokens", "t_abs"):
        if c not in d:
            d[c] = np.nan
    return d


def _has_hashes(df: pd.DataFrame) -> bool:
    return "hash_ids" in df.columns and len(df) > 0 and bool(df["hash_ids"].notna().all())


def prep(df) -> pd.DataFrame:
    """Sorted per-call frame with every derived column the features and metrics use."""
    d = prepare_real(_plain(_as_frame(df)))
    n = len(d)
    first = d["first"].to_numpy()
    d["_s"] = np.cumsum(first) - 1
    inn = d["in_tokens"].to_numpy(float)
    prev_in = np.where(first, 0.0, np.roll(inn, 1))
    nb = np.ceil(inn / BLOCK)
    rb = np.minimum(np.floor(np.minimum(d["prefix"].to_numpy(float), prev_in) / BLOCK), nb)
    d["blocks"] = nb
    d["reuse_blocks"] = np.where(first, 0.0, rb)
    d["reuse_tok"] = np.where(first, 0.0, np.minimum(rb * BLOCK, inn))
    lat = np.nan_to_num(d["latency_s"].to_numpy(float), nan=0.0).clip(min=0)
    t = d["t_rel"].to_numpy(float)
    end_prev = np.roll(t + lat, 1)
    d["_lat"] = lat
    d["idle"] = np.where(first, 0.0, t - end_prev)  # cachesim's TTL age (refresh="end"); may be < 0
    known = d["turn_idx"].notna().groupby(d["_s"]).transform("any").to_numpy(bool) if n else first
    d["turn_known"] = known
    return d


def _provider(d: pd.DataFrame, starts: np.ndarray) -> np.ndarray:
    def code(s):
        s = str(s).lower()
        if re.search(r"claude|anthropic", s):
            return 0.0
        if re.search(r"gpt|codex|openai|^o\d", s):
            return 1.0
        return np.nan
    out = np.full(len(starts), np.nan)
    if "model" in d:
        m = d["model"].to_numpy()[starts]
        lut = {v: code(v) for v in set(m) if v is not None}
        out = np.array([lut.get(v, np.nan) for v in m], dtype=float)
    sid = d["session_id"].to_numpy()[starts]
    pre = np.array([code(str(s).split(":", 1)[0]) if ":" in str(s) else np.nan for s in sid], dtype=float)
    out = np.where(np.isnan(out), pre, out)
    if "source" in d:
        weka = np.array([str(s).startswith("weka") for s in d["source"].to_numpy()[starts]], dtype=bool)
        out = np.where(np.isnan(out) & weka, 0.0, out)
    return out


def _gmedian(values: np.ndarray, mask: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    s = pd.Series(np.where(mask, values, np.nan)).groupby(codes).median()
    out = np.full(n, np.nan)
    out[s.index.to_numpy()] = s.to_numpy()
    return out


# ----------------------------------------------------------------------------- features
def session_features(df, extra: bool = False, engine: str = "auto",
                     prepared: pd.DataFrame | None = None, _unbounded=None) -> pd.DataFrame:
    """One row per session: ``session_id`` + ``FEATURES`` (+ ``EXTRA`` when ``extra=True``).

    Rows are ordered by session_id. ``engine`` only affects ``cacheable_share`` (see module
    docstring). EXTRA: client_id, parent_session_id, calls_per_turn, tokens_per_turn (sum of
    in+out per turn), total_tokens, and the KV footprints in block-seconds: kv_ttl5 = sum_k
    blocks_k * (latency_k + min(idle before k+1, 5 min)), with a 5-min tail after the last call;
    kv_session = the same without the cap and without a tail (blocks held from each call's start
    to the next call's start). Only the live chain is counted (blocks orphaned by a compaction
    are not). max_prompt = largest in_tokens of the session.
    """
    d = prep(df) if prepared is None else prepared
    if engine == "auto":
        engine = "cachesim" if _has_hashes(d) else "closed"
    n = len(d)
    code = d["_s"].to_numpy()
    first = d["first"].to_numpy()
    starts = np.flatnonzero(first)
    ns = len(starts)
    f = pd.DataFrame({"session_id": d["session_id"].to_numpy()[starts]})
    if ns == 0:
        for c in FEATURES + (EXTRA if extra else []):
            f[c] = np.nan
        return f
    cnt = np.bincount(code, minlength=ns).astype(float)
    ts = d["turn_start"].to_numpy(bool)
    known = d["turn_known"].to_numpy(bool)
    turns = np.where(known[starts], np.bincount(code, weights=ts, minlength=ns), np.nan)
    t = d["t_rel"].to_numpy(float)
    lat = d["_lat"].to_numpy()
    inn = d["in_tokens"].to_numpy(float)
    out = d["out_tokens"].to_numpy(float)
    gap = d["gap"].to_numpy(float)
    f["turns"] = turns
    f["calls"] = cnt
    f["duration_s"] = np.maximum.reduceat(t + lat, starts) - t[starts]
    f["new_tokens_med"] = _gmedian(d["new_tokens"].to_numpy(float), ~first, code, ns)
    f["first_prompt"] = inn[starts]
    f["out_tokens_med"] = _gmedian(out, np.ones(n, bool), code, ns)
    f["tool_wait_med_s"] = _gmedian(gap, ~ts & known, code, ns)
    f["human_pause_med_s"] = _gmedian(gap, ts & ~first & known, code, ns)
    cats = call_tool_category(d["tool_names"]) if "tool_names" in d else np.full(n, None, object)
    has_tool = np.array([c is not None for c in cats], dtype=float)
    ntool = np.bincount(code, weights=has_tool, minlength=ns)
    for c in TOOL_CATEGORIES:
        k = np.bincount(code, weights=(cats == c).astype(float), minlength=ns)
        f[f"tool_share_{c}"] = np.where(ntool > 0, k / np.maximum(ntool, 1), np.nan)
    f["compactions"] = np.bincount(code, weights=d["compaction"].to_numpy(float), minlength=ns)
    f["children"], f["max_live_children"] = _fanout(d, starts, f["session_id"].to_numpy(), f["duration_s"].to_numpy())
    if _unbounded is not None:
        hits = _unbounded
    else:
        hits = _cachesim(d, mode="infinite", scope="session") if engine == "cachesim" else d["reuse_tok"].to_numpy(float)
    tok_in = np.bincount(code, weights=inn, minlength=ns)
    f["cacheable_share"] = np.bincount(code, weights=np.nan_to_num(hits), minlength=ns) / np.maximum(tok_in, 1)
    f["provider"] = _provider(d, starts)
    f = f[["session_id"] + FEATURES].copy()
    if extra:
        last = np.ones(n, bool)
        last[:-1] = first[1:]
        idle_next = np.where(last, 0.0, np.roll(d["idle"].to_numpy(float), -1)).clip(min=0)
        nb = d["blocks"].to_numpy(float)
        f["client_id"] = d["client_id"].to_numpy()[starts] if "client_id" in d else None
        f["parent_session_id"] = d["parent_session_id"].to_numpy()[starts] if "parent_session_id" in d else None
        tot = np.bincount(code, weights=inn + out, minlength=ns)
        with np.errstate(invalid="ignore", divide="ignore"):
            f["calls_per_turn"] = cnt / turns
            f["tokens_per_turn"] = tot / turns
        f["total_tokens"] = tot
        hold = lat + np.where(last, KV_TTL_S, np.minimum(idle_next, KV_TTL_S))
        f["kv_ttl5"] = np.bincount(code, weights=nb * hold, minlength=ns)
        f["kv_session"] = np.bincount(code, weights=nb * (lat + idle_next), minlength=ns)
        f["max_prompt"] = np.maximum.reduceat(inn, starts)
    return f


def _fanout(d, starts, sids, duration):
    ns = len(starts)
    nan = np.full(ns, np.nan)
    if "parent_session_id" not in d:
        return nan, nan.copy()
    par = d["parent_session_id"].to_numpy()[starts]
    has = np.array([p is not None and p == p for p in par], dtype=bool)
    if not has.any():
        return nan, nan.copy()
    pos = {s: i for i, s in enumerate(sids)}
    children = np.zeros(ns)
    kids: dict = {}
    for i in np.flatnonzero(has):
        j = pos.get(par[i])
        if j is not None:
            children[j] += 1
            kids.setdefault(j, []).append(i)
    if "t_root_rel" not in d or np.isnan(d["t_root_rel"].to_numpy(float)).all():
        return children, nan.copy()
    t0 = d["t_root_rel"].to_numpy(float)[starts]
    live = np.zeros(ns)
    for j, ks in kids.items():
        ks = np.asarray(ks)
        ev = np.concatenate([t0[ks], t0[ks] + duration[ks]])
        sign = np.concatenate([np.ones(len(ks)), -np.ones(len(ks))])
        o = np.lexsort((-sign, ev))  # a child starting when another ends counts as overlapping
        live[j] = np.cumsum(sign[o]).max()
    return children, live


# ----------------------------------------------------------------------- Level 2: cache
def canonical_starts(d: pd.DataFrame, mean_interarrival_s: float = LRU_INTERARRIVAL_S, seed: int = 0) -> np.ndarray:
    """Per-row absolute time on the canonical schedule (see module docstring). ``d`` = ``prep`` output."""
    first = d["first"].to_numpy()
    starts = np.flatnonzero(first)
    sids = d["session_id"].to_numpy()[starts]
    par = d["parent_session_id"].to_numpy()[starts] if "parent_session_id" in d else np.full(len(starts), None)
    troot = d["t_root_rel"].to_numpy(float)[starts] if "t_root_rel" in d else np.full(len(starts), np.nan)
    pos = {s: i for i, s in enumerate(sids)}
    is_child = np.array([p is not None and p == p and p in pos and not np.isnan(tr) for p, tr in zip(par, troot)],
                        dtype=bool)
    roots = np.flatnonzero(~is_child)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(roots))
    st = np.zeros(len(starts))
    st[roots[order]] = np.cumsum(rng.exponential(mean_interarrival_s, len(roots)))
    for i in np.flatnonzero(is_child):
        st[i] = st[pos[par[i]]] + troot[i]
    return st[np.cumsum(first) - 1] + d["t_rel"].to_numpy(float)


def _lru_session_hits(d: pd.DataFrame, t_abs: np.ndarray, capacity_tokens: float) -> np.ndarray:
    from collections import OrderedDict
    o = np.lexsort((d["req_idx"].to_numpy(), t_abs))
    sess = d["_s"].to_numpy()[o]
    reuse = d["reuse_tok"].to_numpy(float)[o]
    size = (d["blocks"].to_numpy(float) * BLOCK)[o]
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
        while used > capacity_tokens and cache:
            _, v = cache.popitem(last=False)
            used -= v
    res = np.empty_like(hits)
    res[o] = hits
    return res


def _cachesim(d: pd.DataFrame, **kw) -> np.ndarray:
    from .. import cachesim
    dd = d.assign(new_tokens=d["new_reported"]) if "new_reported" in d else d
    synth = None if _has_hashes(dd) else "logical"
    res = cachesim.simulate(dd, block_size=BLOCK, synth=synth, **kw)
    return res["hit_tokens"].to_numpy(float)


def cache_hits(d: pd.DataFrame, engine: str = "auto", lru: bool = True,
               lru_interarrival_s: float = LRU_INTERARRIVAL_S, lru_capacity_tokens: float = LRU_CAPACITY_TOKENS,
               schedule_seed: int = 0) -> dict:
    """Per-call hit tokens under each cache configuration. ``d`` = ``prep`` output.

    Keys: "unbounded", "ttl1", "ttl5", "ttl10", "ttl60" (session scope) and, with ``lru=True``, "lru"
    (global, canonical schedule over ALL sessions of ``d``; ``lru="only"`` returns just that).
    ``summarize`` uses ``lru_hit_ratio`` (fixed-size subsamples) instead of the all-session LRU.
    """
    if engine == "auto":
        engine = "cachesim" if _has_hashes(d) else "closed"
    H = {}
    if lru == "only":
        t_abs = canonical_starts(d, lru_interarrival_s, schedule_seed)
        if engine == "closed":
            return {"lru": _lru_session_hits(d, t_abs, lru_capacity_tokens)}
        return {"lru": _cachesim(d.assign(t_abs=t_abs), mode="lru", scope="global",
                                 capacity_blocks=int(lru_capacity_tokens // BLOCK))}
    if engine == "closed":
        h = d["reuse_tok"].to_numpy(float)
        idle = d["idle"].to_numpy(float)
        H["unbounded"] = h
        for m in TTLS_MIN:
            H[f"ttl{m}"] = np.where(idle <= 60.0 * m, h, 0.0)
        if lru:
            H["lru"] = _lru_session_hits(d, canonical_starts(d, lru_interarrival_s, schedule_seed), lru_capacity_tokens)
    elif engine == "cachesim":
        H["unbounded"] = _cachesim(d, mode="infinite", scope="session")
        for m in TTLS_MIN:
            H[f"ttl{m}"] = _cachesim(d, mode="ttl", ttl_s=60.0 * m, scope="session")
        if lru:
            dd = d.assign(t_abs=canonical_starts(d, lru_interarrival_s, schedule_seed))
            H["lru"] = _cachesim(dd, mode="lru", capacity_blocks=int(lru_capacity_tokens // BLOCK), scope="global")
    else:
        raise ValueError(engine)
    return H


def lru_hit_ratio(d: pd.DataFrame, engine: str = "closed", n_sessions: int = LRU_SESSIONS, reps: int = LRU_REPS,
                  seed: int = 0) -> float:
    """Token-weighted LRU hit ratio on the canonical schedule, averaged over seeded subsamples of
    ``n_sessions`` root sessions (children follow their root). ``d`` = ``prep`` output."""
    first = d["first"].to_numpy()
    sid = d["session_id"].to_numpy()
    par = d["parent_session_id"].to_numpy() if "parent_session_id" in d else np.full(len(d), None)
    root = np.array([s if (p is None or p != p) else p for s, p in zip(sid[first], par[first])], dtype=object)
    roots = np.array(sorted(set(root)), dtype=object)
    code = d["_s"].to_numpy()
    out = []
    for r in range(reps if len(roots) > n_sessions else 1):
        if len(roots) > n_sessions:
            keep = set(np.random.default_rng([seed, r]).choice(roots, n_sessions, replace=False))
            m = np.array([x in keep for x in root], dtype=bool)[code]
            dd = d[m]
        else:
            dd = d
        h = cache_hits(dd, engine, lru="only", schedule_seed=seed + r)["lru"]
        out.append(_ratio(h, dd["in_tokens"].to_numpy(float)))
    return float(np.mean(out)) if out else np.nan


def _ratio(hits, inn) -> float:
    return float(np.nansum(hits) / max(inn.sum(), 1.0))


def _hit_by_position(d, hits) -> np.ndarray:
    pos = np.minimum(d["step_pos"].to_numpy(), MAX_POS)
    inn = d["in_tokens"].to_numpy(float)
    num = np.bincount(pos, weights=np.nan_to_num(hits), minlength=MAX_POS + 1)[1:]
    den = np.bincount(pos, weights=inn, minlength=MAX_POS + 1)[1:]
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def _hit_vs_gap(d, hits) -> np.ndarray:
    m = ~d["first"].to_numpy()
    b = np.digitize(d["gap"].to_numpy(float)[m], GAP_BINS[1:-1])
    num = np.bincount(b, weights=np.nan_to_num(hits)[m], minlength=len(GAP_LABELS))
    den = np.bincount(b, weights=d["in_tokens"].to_numpy(float)[m], minlength=len(GAP_LABELS))
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


# ------------------------------------------------------------------------ distances
def _log(x):
    return np.log10(1.0 + np.clip(np.asarray(x, dtype=float), 0, None))


def w1(a, b, log: bool = True) -> float:
    """1-Wasserstein distance between two samples, on log10(1+x) by default. NaN dropped."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(wasserstein_distance(_log(a), _log(b)) if log else wasserstein_distance(a, b))


def top_share(counts, q: float = 0.05) -> float:
    c = np.sort(np.asarray(counts, dtype=float))[::-1]
    if len(c) == 0:
        return np.nan
    k = max(1, int(np.ceil(q * len(c))))
    return float(c[:k].sum() / max(c.sum(), 1))


def _mean_pdist(A, B, same: bool, chunk: int = 256) -> float:
    tot = 0.0
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        tot += np.sqrt(((a[:, None, :] - B[None, :, :]) ** 2).sum(-1)).sum()
    n, m = len(A), len(B)
    return tot / (n * (n - 1)) if same else tot / (n * m)


def energy_distance(X, Y, max_n: int = 2500, seed: int = 0) -> float:
    """sqrt of the (U-statistic) energy distance between two point clouds, clipped at 0.

    D^2 = 2 E|X-Y| - E|X-X'| - E|Y-Y'| with Euclidean norm. Each side is subsampled without
    replacement to ``max_n`` points (fixed seed) to bound the O(n^2) cost.
    """
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    rng = np.random.default_rng(seed)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    if len(Y) > max_n:
        Y = Y[rng.choice(len(Y), max_n, replace=False)]
    if len(X) < 2 or len(Y) < 2:
        return np.nan
    d2 = 2 * _mean_pdist(X, Y, False) - _mean_pdist(X, X, True) - _mean_pdist(Y, Y, True)
    return float(np.sqrt(max(d2, 0.0)))


def joint_distance(real_feats: pd.DataFrame, synth_feats: pd.DataFrame, cols=JOINT) -> float:
    """Joint-structure metric: energy distance on standardized log features (default turns, calls,
    tokens/turn).

    Why energy distance: it is a metric on distributions (zero iff the joint laws are equal), so
    unlike the per-feature W1 it sees dependence between the columns; it has no tuning parameter
    (MMD needs a kernel bandwidth, sliced Wasserstein a number of random projections and a seed);
    it is rotation invariant and cheap in 3-D. Features are log10(1+x), then centred and scaled by
    the REAL side's mean and sd, so the unit is "real standard deviations" and both sides share
    one transform. Rows with a NaN in any column are dropped; columns that are entirely NaN on
    either side (e.g. turns on Weka) are left out.
    """
    cols = [c for c in cols if real_feats[c].notna().any() and synth_feats[c].notna().any()]
    if not cols:
        return np.nan
    R = _log(real_feats[cols].dropna().to_numpy(float))
    S = _log(synth_feats[cols].dropna().to_numpy(float))
    if len(R) < 2 or len(S) < 2:
        return np.nan
    mu, sd = R.mean(0), R.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return energy_distance((R - mu) / sd, (S - mu) / sd)


# -------------------------------------------------------------------------- novelty
def _novelty_space(train: pd.DataFrame, others: list):
    cols = [c for c in FEATURES if c != "provider" and train[c].notna().any()]

    def tr(f):
        return np.column_stack([f[c].to_numpy(float) if c in LINEAR_FEATURES else _log(f[c].to_numpy(float))
                                for c in cols])
    T = tr(train)
    mu, sd = np.nanmean(T, 0), np.nanstd(T, 0)
    keep = sd > 0
    miss = np.isnan(T).any(0) & keep

    def z(f):
        A = tr(f)
        Z = np.where(np.isnan(A), 0.0, (A - mu) / np.where(keep, sd, 1.0))[:, keep]
        return np.column_stack([Z, np.isnan(A)[:, miss].astype(float)])
    return z(train), [z(o) for o in others], [c for c, k in zip(cols, keep) if k]


def nn_distance(A: np.ndarray, B: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Euclidean distance from each row of A to its nearest row of B (brute force, chunked)."""
    out = np.empty(len(A))
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        out[i:i + chunk] = np.sqrt(((a[:, None, :] - B[None, :, :]) ** 2).sum(-1).min(1))
    return out


def novelty(train_feats: pd.DataFrame, synth_feats: pd.DataFrame, heldout_feats: pd.DataFrame | None = None) -> dict:
    """Distance of each synthetic session to its nearest TRAINING session, against the same for held-out real sessions.

    Space: every feature in ``FEATURES`` except provider that training can provide, log10(1+x)
    (shares linear), standardized by the training mean and sd; NaN -> 0 (the training mean) plus a
    missing-indicator dimension per feature with NaN in training. Returns
      novelty_nn_median      median nearest-training distance of synthetic sessions
      novelty_dup_share      share of synthetic sessions at distance < 1e-9 (copies of a training row)
      novelty_heldout_median the same median for held-out real sessions            (needs heldout)
      novelty_median_ratio   synthetic median / held-out median: << 1 memorizing, >> 1 implausible
      novelty_ks             two-sample KS statistic between the two distance distributions
    """
    others = [synth_feats] + ([heldout_feats] if heldout_feats is not None else [])
    Zt, (Zs, *rest), _ = _novelty_space(train_feats, others)
    ds = nn_distance(Zs, Zt)
    out = {"novelty_nn_median": float(np.median(ds)), "novelty_dup_share": float((ds < 1e-9).mean())}
    if rest:
        dh = nn_distance(rest[0], Zt)
        out["novelty_heldout_median"] = float(np.median(dh))
        out["novelty_median_ratio"] = float(np.median(ds) / max(np.median(dh), 1e-12))
        out["novelty_ks"] = float(ks_2samp(ds, dh).statistic)
    return out


# ------------------------------------------------- root scope, block footprint, structure
def _root_codes(d: pd.DataFrame):
    """(dense root code per row, is-child flag per row). Root = parent_session_id if set, else session_id."""
    sid = d["session_id"].to_numpy()
    par = d["parent_session_id"].to_numpy() if "parent_session_id" in d else np.full(len(d), None, dtype=object)
    child = np.array([p is not None and p == p for p in par], dtype=bool)
    root = np.where(child, par, sid)
    return pd.factorize(root)[0], child


def _root_clock(d: pd.DataFrame) -> np.ndarray:
    """Request start on the root's clock: t_root_rel when every row has it, else t_rel (cachesim's rule)."""
    if "t_root_rel" in d:
        t = d["t_root_rel"].to_numpy(float)
        if len(t) and not np.isnan(t).any():
            return t
    return d["t_rel"].to_numpy(float)


def root_scope_pass(d: pd.DataFrame, kv_ttl_s: float = KV_TTL_S) -> dict:
    """One pass over the hash ids with one cache per root. ``d`` = ``prep`` output with hash_ids on every row.

    Returns per-call hit tokens for "unbounded" and "ttl<m>" (identical to
    ``cachesim.simulate(scope="root", refresh="end")``: prefix semantics, a block's age is the
    lookup time minus the END of the last request that held it) and the per-root footprints
    ``kv_ttl`` / ``kv_session`` in block-seconds (index = root code of ``_root_codes``).
    """
    n = len(d)
    rc, _ = _root_codes(d)
    t = _root_clock(d)
    lat = d["_lat"].to_numpy(float)
    end = t + lat
    hv = d["hash_ids"].to_numpy()
    sc = d["_s"].to_numpy()
    req = d["req_idx"].to_numpy()
    inn = d["in_tokens"].to_numpy(float)
    bs = d["block_size"].to_numpy(float) if "block_size" in d else np.full(n, float(BLOCK))
    bs = np.where(np.isnan(bs), float(BLOCK), bs)
    ttls = [60.0 * m for m in TTLS_MIN]
    hit = np.zeros((1 + len(ttls), n))
    nroot = int(rc.max()) + 1 if n else 0
    kv_ttl, kv_ses = np.zeros(nroot), np.zeros(nroot)
    for g, idx in pd.Series(np.arange(n)).groupby(rc, sort=False).indices.items():
        idx = np.asarray(idx)
        ts = pd.Series(t[idx]).groupby(sc[idx]).cummax().to_numpy()
        idx = idx[np.lexsort((req[idx], sc[idx], ts))]  # time order in the root, req order in a session
        raw = [np.asarray(hv[i], dtype=np.int64) for i in idx]
        lens = np.array([len(x) for x in raw])
        if lens.sum() == 0:
            continue
        inv, uniq = pd.factorize(np.concatenate(raw))
        offs = np.concatenate([[0], np.cumsum(lens)])
        nk = len(uniq)
        last = np.full(nk, -np.inf)
        acc = np.zeros(nk)
        born = np.full(nk, np.nan)
        for j, i in enumerate(idx):
            ids = inv[offs[j]:offs[j + 1]]
            nb = len(ids)
            if nb == 0:
                continue
            lv = last[ids]
            seen = lv > -np.inf
            h0 = nb if seen.all() else int(np.argmin(seen))
            hit[0, i] = h0
            if h0:
                age = t[i] - lv
                for k, ttl in enumerate(ttls):
                    ok = age <= ttl
                    hit[k + 1, i] = nb if ok.all() else int(np.argmin(ok))
            # residency: the running request, then min(time to the next touch, ttl) after every touch
            with np.errstate(invalid="ignore"):
                acc[ids] = acc[ids] + np.where(seen, np.minimum(np.maximum(end[i] - lv, 0.0), kv_ttl_s), lat[i])
            born[ids[~seen]] = t[i]
            last[ids] = np.maximum(lv, end[i])
        kv_ttl[g] = acc.sum() + kv_ttl_s * nk
        kv_ses[g] = np.nansum(end[idx].max() - born)
    out = {"unbounded": np.minimum(hit[0] * bs, inn), "kv_ttl": kv_ttl, "kv_session": kv_ses}
    for k, m in enumerate(TTLS_MIN):
        out[f"ttl{m}"] = np.minimum(hit[k + 1] * bs, inn)
    return out


def kv_blocks(d: pd.DataFrame, kv_ttl_s: float = KV_TTL_S) -> tuple:
    """Per-root footprints (kv_ttl, kv_session) of the LOGICAL chain, in block-seconds.

    Same definition as ``root_scope_pass`` applied to the ids ``cachesim`` would synthesize
    (tests check the identity): call k keeps ``reuse_blocks`` of the previous call's chain and
    adds fresh blocks; blocks it drops stay resident for the TTL (TTL version) or to the end of
    the root (session version).
    """
    rc, _ = _root_codes(d)
    nroot = int(rc.max()) + 1 if len(d) else 0
    first = d["first"].to_numpy()
    t = _root_clock(d)
    lat = d["_lat"].to_numpy(float)
    end = t + lat
    rb = d["reuse_blocks"].to_numpy(float)
    fresh = d["blocks"].to_numpy(float) - rb
    since = np.where(first, 0.0, np.minimum(np.maximum(end - np.roll(end, 1), 0.0), kv_ttl_s))
    kv_ttl = np.bincount(rc, weights=rb * since + fresh * lat + kv_ttl_s * fresh, minlength=nroot)
    t_end = np.full(nroot, -np.inf)
    np.maximum.at(t_end, rc, end)
    kv_ses = np.bincount(rc, weights=fresh * (t_end[rc] - t), minlength=nroot)
    return kv_ttl, kv_ses


def _structure(d: pd.DataFrame, f: pd.DataFrame, unbounded: np.ndarray) -> tuple:
    """Call-level structure: (scalars, pre-compaction prompt sizes). See module docstring."""
    first = d["first"].to_numpy()
    nf = ~first
    code = d["_s"].to_numpy()
    inn = d["in_tokens"].to_numpy(float)
    new = d["new_tokens"].to_numpy(float)
    comp = d["compaction"].to_numpy(bool) & nf
    prev_in = np.roll(inn, 1)
    rewrite = nf & (inn < prev_in) & ~comp
    n_nf = max(int(nf.sum()), 1)
    miss = np.maximum(inn - np.nan_to_num(unbounded), 0.0)
    sc = {"rewrite_share": float(rewrite.sum() / n_nf), "zero_new_share": float((nf & (new <= 0)).sum() / n_nf),
          "rewrite_miss_share": float(miss[rewrite].sum() / max(miss.sum(), 1.0))}
    nb = d["blocks"].to_numpy(float)
    starts = np.flatnonzero(first)
    if len(d):
        side = nb < np.minimum(SIDE_TOKENS / BLOCK, 0.25 * np.maximum.reduceat(nb, starts)[code])
        sc["side_call_share"] = float(side.mean())
    else:
        sc["side_call_share"] = np.nan
    prev_nf = np.roll(nf, 1)
    med = f["new_tokens_med"].to_numpy(float)[code] if len(d) else new
    r = _log(new) - _log(med)
    m = nf & prev_nf & ~np.isnan(r) & ~np.isnan(np.roll(r, 1))
    sc["lag1_resid_new"] = _corr(np.roll(r, 1)[m], r[m])
    tw = ~d["turn_start"].to_numpy(bool) & d["turn_known"].to_numpy(bool)
    med = f["tool_wait_med_s"].to_numpy(float)[code] if len(d) else new
    r = _log(d["gap"].to_numpy(float)) - _log(med)
    m = tw & np.roll(tw, 1) & ~np.isnan(r) & ~np.isnan(np.roll(r, 1))
    sc["lag1_resid_tool_wait"] = _corr(np.roll(r, 1)[m], r[m])
    return sc, prev_in[comp]


def _fanout_extra(d: pd.DataFrame, rc: np.ndarray) -> tuple:
    """(scalars, peak in-flight requests per root). NaN / None without parent links or a root clock."""
    nan = {"sibling_call_share": np.nan, "parent_busy_share": np.nan}
    if "parent_session_id" not in d or "t_root_rel" not in d or not d["parent_session_id"].notna().any() \
            or d["t_root_rel"].isna().any():
        return nan, None
    from . import fanout
    t = fanout.extract(d.assign(latency_s=d["_lat"]))
    C, R = t.children, t.roots
    sc = {"sibling_call_share": float(C["sib_calls"].sum() / max(C["calls"].sum(), 1)) if len(C) else 0.0,
          "parent_busy_share": float(R["calls_while_child"].sum() / max(R["calls"].sum(), 1))}
    start = d["t_root_rel"].to_numpy(float)
    end = start + d["_lat"].to_numpy(float)
    peak = np.zeros(int(rc.max()) + 1)
    for g, idx in pd.Series(np.arange(len(d))).groupby(rc, sort=False).indices.items():
        peak[g] = fanout.max_overlap(start[idx], end[idx])
    return sc, peak


# ------------------------------------------------------------------------ summaries
def _corr(x, y) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def summarize(df, engine: str = "auto", lru: bool = True, schedule_seed: int = 0) -> dict:
    """Everything the metrics need about one set of sessions (real or synthetic).

    Keys: ``feats`` (session_features with EXTRA), ``calls`` (pooled per-call samples), ``scalars``
    (Phi as numbers: hit ratios, shares, correlations), ``hit_by_pos``, ``hit_vs_gap``, ``engine``,
    ``roots`` (one row per root session: block footprints, peak in-flight requests).
    """
    d = prep(df)
    if engine == "auto":
        engine = "cachesim" if _has_hashes(d) else "closed"
    H = cache_hits(d, engine, lru=False)
    f = session_features(d, extra=True, engine=engine, prepared=d, _unbounded=H["unbounded"])
    first = d["first"].to_numpy()
    ts = d["turn_start"].to_numpy(bool)
    known = d["turn_known"].to_numpy(bool)
    inn = d["in_tokens"].to_numpy(float)
    gap = d["gap"].to_numpy(float)
    calls = {"prompt": inn, "new_tokens": d["new_tokens"].to_numpy(float)[~first],
             "out_tokens": d["out_tokens"].to_numpy(float),
             "tool_wait": gap[~ts & known], "human_pause": gap[ts & ~first & known]}
    sc = {"n_sessions": len(f), "n_calls": len(d)}
    li = _log(inn)
    sc["lag1_prompt"] = _corr(np.roll(li, 1)[~first], li[~first])
    code = d["_s"].to_numpy()
    mean_s = (np.bincount(code, weights=li) / np.maximum(np.bincount(code), 1))[code] if len(d) else li
    sc["lag1_prompt_within"] = _corr((np.roll(li, 1) - mean_s)[~first], (li - mean_s)[~first])
    comp = d["compaction"].to_numpy(bool)
    sc["compaction_share"] = float((f["compactions"] > 0).mean()) if len(f) else np.nan
    prev_in = np.roll(inn, 1)
    sc["compaction_drop"] = float(np.median(1 - inn[comp] / prev_in[comp])) if comp.any() else np.nan
    ch = f["children"].to_numpy(float)
    roots = f["parent_session_id"].isna().to_numpy()
    sc["spawn_share"] = float((ch[roots] > 0).mean()) if len(f) and not np.isnan(ch).all() and roots.any() else np.nan
    sc["top5_share"] = top_share(f["calls"].to_numpy())
    for k, h in H.items():
        sc[f"hit_{k}"] = _ratio(h, inn)
    if lru:
        sc["hit_lru"] = lru_hit_ratio(d, engine, seed=schedule_seed)
    sc["kv_ttl5_mean"] = float(f["kv_ttl5"].mean()) if len(f) else np.nan
    # ---- second metric set
    st, calls["precompact_prompt"] = _structure(d, f, H["unbounded"])
    sc.update(st)
    rc, child = _root_codes(d)
    sc["has_parents"] = bool(child.any())
    if engine == "cachesim" and _has_hashes(d):
        P = root_scope_pass(d)
        kv_t, kv_s = P["kv_ttl"], P["kv_session"]
    else:  # logical chains are per session: root scope = session scope
        P = H
        kv_t, kv_s = kv_blocks(d)
    for k in H:
        sc[f"hit_root_{k}"] = _ratio(P[k], inn)
    sc["hit_root_children"] = _ratio(P["unbounded"][child], inn[child]) if child.any() else np.nan
    fo, peak = _fanout_extra(d, rc)
    sc.update(fo)
    roots = pd.DataFrame({"kv_blocks_ttl5": kv_t, "kv_blocks_session": kv_s,
                          "inflight_peak": peak if peak is not None else np.nan})
    return {"feats": f, "calls": calls, "scalars": sc, "engine": engine, "roots": roots,
            "hit_by_pos": _hit_by_position(d, H["ttl5"]), "hit_vs_gap": _hit_vs_gap(d, H["ttl5"])}


def describe(df, **kw) -> dict:
    """Phi of a set of sessions as a flat dict of numbers (scalars + feature medians)."""
    S = summarize(df, **kw)
    out = dict(S["scalars"])
    out.update({f"median_{c}": float(S["feats"][c].median()) for c in FEATURES})
    return out


def _mae(a, b) -> float:
    m = ~(np.isnan(a) | np.isnan(b))
    return float(np.abs(a[m] - b[m]).mean()) if m.any() else np.nan


def _metric_levels() -> dict:
    l1 = [f"f_{c}" for c in FEATURES] + ["f_calls_per_turn", "c_prompt", "c_new_tokens", "c_out_tokens",
                                        "c_tool_wait", "c_human_pause", "lag1_prompt", "lag1_prompt_within",
                                        "compaction_share", "compaction_drop", "fanout_spawn_share",
                                        "fanout_children", "fanout_max_live", "joint_energy", "top5_share"]
    l1 += ["f_max_prompt", "c_precompact_prompt", "lag1_resid_new", "lag1_resid_tool_wait", "rewrite_share",
           "rewrite_miss_share", "zero_new_share", "side_call_share", "fanout_children_root",
           "fanout_sibling_call_share", "fanout_parent_busy_share", "fanout_inflight_peak"]
    l2 = ["hit_unbounded", "hit_lru", *[f"hit_ttl{m}" for m in TTLS_MIN], "hit_by_pos", "hit_vs_gap",
          "kv_ttl5", "kv_session"]
    l2 += ["hit_root_unbounded", *[f"hit_root_ttl{m}" for m in TTLS_MIN], "hit_root_children",
           "kv_blocks_ttl5", "kv_blocks_session"]
    nov = ["novelty_nn_median", "novelty_dup_share", "novelty_heldout_median", "novelty_median_ratio", "novelty_ks"]
    return {**{m: "L1" for m in l1}, **{m: "L2" for m in l2}, **{m: "novelty" for m in nov}}


#: metric -> level. L1/L2 metrics are errors against the reference set: 0 is perfect, lower is better.
METRICS: dict = _metric_levels()


def compare_summaries(R: dict, S: dict) -> dict:
    """Errors of summary S against reference summary R. See ``compare`` for the metric list."""
    fr, fs = R["feats"], S["feats"]
    e = {}
    for c in FEATURES:
        if c == "provider":
            a, b = fr[c].mean(), fs[c].mean()
            e["f_provider"] = float(abs(a - b)) if a == a and b == b else np.nan
        else:
            e[f"f_{c}"] = w1(fr[c], fs[c], log=c not in LINEAR_FEATURES)
    e["f_calls_per_turn"] = w1(fr["calls_per_turn"], fs["calls_per_turn"])
    for k in ("prompt", "new_tokens", "out_tokens", "tool_wait", "human_pause"):
        e[f"c_{k}"] = w1(R["calls"][k], S["calls"][k])
    a, b = R["scalars"], S["scalars"]
    for k in ("lag1_prompt", "lag1_prompt_within", "compaction_share"):
        e[k] = abs(a[k] - b[k])
    # a side without any compaction has a drop of 0: a generator that never compacts is charged the full real drop
    e["compaction_drop"] = float(abs(np.nan_to_num(a["compaction_drop"]) - np.nan_to_num(b["compaction_drop"])))
    # Reference with parent links, synthetic set without any: charged as "nothing spawns" (0), not NaN.
    fan = bool(a.get("has_parents")) and not b.get("has_parents")

    def zero(x):
        x = np.asarray(x, dtype=float)
        return np.zeros(1) if fan and (len(x) == 0 or np.isnan(x).all()) else x
    e["fanout_spawn_share"] = abs(a["spawn_share"] - (0.0 if fan else b["spawn_share"]))
    sp_r, sp_s = fr[fr["children"] > 0], fs[fs["children"] > 0]
    e["fanout_children"] = w1(sp_r["children"], zero(sp_s["children"]))
    e["fanout_max_live"] = w1(sp_r["max_live_children"], zero(sp_s["max_live_children"]))
    e["joint_energy"] = joint_distance(fr, fs)
    e["top5_share"] = abs(a["top5_share"] - b["top5_share"])
    for k in ["unbounded", "lru", *[f"ttl{m}" for m in TTLS_MIN]]:
        e[f"hit_{k}"] = abs(a[f"hit_{k}"] - b[f"hit_{k}"]) if f"hit_{k}" in a and f"hit_{k}" in b else np.nan
    e["hit_by_pos"] = _mae(R["hit_by_pos"], S["hit_by_pos"])
    e["hit_vs_gap"] = _mae(R["hit_vs_gap"], S["hit_vs_gap"])
    e["kv_ttl5"] = w1(fr["kv_ttl5"], fs["kv_ttl5"])
    e["kv_session"] = w1(fr["kv_session"], fs["kv_session"])
    # ---- second metric set (summaries made before it existed give NaN)
    nan = np.nan
    e["f_max_prompt"] = w1(fr["max_prompt"], fs["max_prompt"]) if "max_prompt" in fr and "max_prompt" in fs else nan
    pr, ps = R["calls"].get("precompact_prompt"), S["calls"].get("precompact_prompt")
    e["c_precompact_prompt"] = w1(pr, ps) if pr is not None and ps is not None else nan
    for k in ("lag1_resid_new", "lag1_resid_tool_wait", "rewrite_share", "rewrite_miss_share", "zero_new_share",
              "side_call_share"):
        e[k] = abs(a.get(k, nan) - b.get(k, nan))
    if a.get("has_parents"):
        root_r = fr["parent_session_id"].isna().to_numpy()
        root_s = fs["parent_session_id"].isna().to_numpy()
        e["fanout_children_root"] = w1(fr["children"][root_r], zero(fs["children"][root_s]))
        for k, name in (("sibling_call_share", "fanout_sibling_call_share"), ("parent_busy_share", "fanout_parent_busy_share")):
            e[name] = abs(a.get(k, nan) - (0.0 if fan else b.get(k, nan)))
        e["fanout_inflight_peak"] = w1(R["roots"]["inflight_peak"], S["roots"]["inflight_peak"]) \
            if "roots" in R and "roots" in S else nan
        for k in ["unbounded", *[f"ttl{m}" for m in TTLS_MIN], "children"]:
            e[f"hit_root_{k}"] = abs(a.get(f"hit_root_{k}", nan) - b.get(f"hit_root_{k}", nan))
    else:
        for k in ("fanout_children_root", "fanout_sibling_call_share", "fanout_parent_busy_share", "fanout_inflight_peak",
                  "hit_root_unbounded", *[f"hit_root_ttl{m}" for m in TTLS_MIN], "hit_root_children"):
            e[k] = nan
    for k in ("kv_blocks_ttl5", "kv_blocks_session"):
        e[k] = w1(R["roots"][k], S["roots"][k]) if "roots" in R and "roots" in S else nan
    return {k: float(v) for k, v in e.items()}


def joint_engine(*frames) -> str:
    """One Level 2 engine for all sides: cachesim if any side has hash_ids on every row, else closed."""
    return "cachesim" if any(_has_hashes(_as_frame(x)) for x in frames) else "closed"


def compare(real_df, synth_df, train_df=None, engine: str = "auto", lru: bool = True) -> dict:
    """Full metric vector of ``synth_df`` against ``real_df`` (both unified frames or list[Session]).

    Names and levels are in ``METRICS``. L1/L2 values are errors (0 = identical, lower is better).
    Level 1
      f_<feature>          W1 between the two session populations, per feature of ``FEATURES``, on
                           log10(1+x) (shares: linear; provider: |difference of openai share|)
      f_calls_per_turn     same for calls/turns
      c_prompt, c_new_tokens, c_out_tokens   W1 on log10(1+x), pooled over calls
      c_tool_wait, c_human_pause             W1 on log10(1+s), pooled over calls
      lag1_prompt          |diff| of the lag-1 correlation of consecutive log prompt lengths (pooled)
      lag1_prompt_within   same after removing each session's mean log prompt
      compaction_share     |diff| of the share of sessions with >= 1 compaction
      compaction_drop      |diff| of the median relative prompt drop at a compaction
      fanout_spawn_share   |diff| of the share of root sessions with >= 1 child
      fanout_children, fanout_max_live   W1 (log) over spawning sessions
      joint_energy         energy distance on standardized log (turns, calls, tokens/turn); ``joint_distance``
      top5_share           |diff| of the share of calls in the top 5% of sessions
    Level 2 (one engine and one setting for both sides)
      hit_unbounded, hit_ttl{1,5,10,60}, hit_lru   |diff| of the token-weighted hit ratio
      hit_by_pos           MAE over positions-in-turn 1..10 of the token-weighted hit ratio, TTL 5 min
      hit_vs_gap           MAE over idle-gap bins (``GAP_LABELS``) of the same
      kv_ttl5, kv_session  W1 (log) of the per-session KV footprint in block-seconds
    Novelty (only with ``train_df``; ``real_df`` plays the held-out set): see ``novelty``.
    Second set (definitions in the module docstring)
      f_max_prompt         W1 (log) of the per-session largest prompt
      c_precompact_prompt  W1 (log) of the prompt just before a flagged compaction
      lag1_resid_new, lag1_resid_tool_wait   |diff| of the lag-1 correlation of per-call residuals
      rewrite_share, zero_new_share          |diff| of the share of non-first calls
      rewrite_miss_share   |diff| of the share of unbounded-cache miss tokens carried by rewrites
      side_call_share      |diff| of the share of calls that are side calls
      fanout_children_root W1 (log) of children per ROOT session (zeros included)
      fanout_sibling_call_share   |diff| of the share of child calls started while a sibling is alive
      fanout_parent_busy_share    |diff| of the share of root calls started while a child is alive
      fanout_inflight_peak W1 (log) of the peak number of requests in flight per root
      hit_root_unbounded, hit_root_ttl{1,5,10,60}   |diff| of the hit ratio with one cache per root
      hit_root_children    the same over the calls of child sessions only (unbounded)
      kv_blocks_ttl5, kv_blocks_session      W1 (log) of distinct resident block-seconds per root
    """
    real_df, synth_df = _as_frame(real_df), _as_frame(synth_df)
    if engine == "auto":
        engine = joint_engine(real_df, synth_df)
    R = summarize(real_df, engine=engine, lru=lru)
    S = summarize(synth_df, engine=engine, lru=lru)
    e = compare_summaries(R, S)
    if train_df is not None:
        e.update(novelty(session_features(train_df, engine="closed"), S["feats"], R["feats"]))
    return e


# -------------------------------------------------------------------------- anchors
def anchor_replay(train_df: pd.DataFrame, n_sessions: int, seed: int = 0) -> pd.DataFrame:
    """``replay`` anchor: ``n_sessions`` root sessions drawn with replacement from training, copied
    unchanged (children come with their root). New ids, ``t_abs`` and ``client_id`` null."""
    d = train_df.sort_values(["session_id", "req_idx"], kind="stable")
    par = d["parent_session_id"] if "parent_session_id" in d else pd.Series(None, index=d.index, dtype=object)
    root = d["session_id"].astype(object).where(par.isna(), par.astype(object)).to_numpy()
    idx = pd.Series(np.arange(len(d))).groupby(root, sort=True).indices
    keys = np.array(sorted(idx), dtype=object)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(keys), n_sessions)
    rows = [idx[keys[k]] for k in pick]
    take = np.concatenate(rows)
    tag = np.repeat(np.arange(n_sessions), [len(r) for r in rows]).astype(str).astype(object)
    out = d.iloc[take].copy().reset_index(drop=True)
    old = out["session_id"].astype(str).to_numpy().astype(object)
    pre = "replay-" + tag + "|"
    if "parent_session_id" in out:
        p = out["parent_session_id"]
        out["parent_session_id"] = np.where(p.isna().to_numpy(), None, pre + p.astype(str).to_numpy().astype(object))
    out["source_session"] = old
    out["session_id"] = pre + old
    out["t_abs"] = np.nan
    out["client_id"] = None
    out["source"] = "anchor:replay"
    return out


def anchor_bad(train_df: pd.DataFrame, n_sessions: int, seed: int = 0) -> pd.DataFrame:
    """``bad`` anchor: i.i.d. per request. A per-request model has no notion of a session, so session
    lengths are geometric (memoryless continuation) with the training mean calls/session; then
    every call's in_tokens, out_tokens, idle gap, latency, kind and tools are drawn INDEPENDENTLY
    of each other and of the neighbouring calls from the pooled training calls. No reuse is
    reported (new_tokens and cached tokens null), so, like any trace without hashes, it is scored
    under the logical chain rule: a call that happens to be longer than its predecessor reuses it.
    """
    rng = np.random.default_rng(seed)
    d = train_df
    lens = rng.geometric(min(1.0, d["session_id"].nunique() / max(len(d), 1)), n_sessions)
    n = int(lens.sum())
    code = np.repeat(np.arange(n_sessions), lens)
    first = np.ones(n, bool)
    first[1:] = code[1:] != code[:-1]

    def draw(values):
        v = np.asarray(values)
        return v[rng.integers(0, len(v), n)]
    gaps = pd.to_numeric(d["gap_before_s"], errors="coerce").dropna().to_numpy(float)
    gap = np.where(first, 0.0, draw(gaps)) if len(gaps) else np.zeros(n)
    lats = pd.to_numeric(d["latency_s"], errors="coerce").dropna().to_numpy(float) if "latency_s" in d else []
    lat = draw(lats) if len(lats) else np.zeros(n)
    kind = draw(d["kind"].astype(object).to_numpy())
    step = np.where(first, 0.0, np.roll(lat, 1) + np.maximum(gap, 0))
    cs = np.cumsum(step)
    t_rel = cs - np.repeat(cs[first], lens)
    is_user = (kind == "user").astype(np.int64)
    u = np.cumsum(is_user)
    turn = np.maximum(u - np.repeat((u - is_user)[first], lens) - 1, 0)
    req = np.arange(n) - np.repeat(np.flatnonzero(first), lens)
    out = pd.DataFrame({
        "source": "anchor:bad", "client_id": None, "session_id": "bad-" + code.astype(str).astype(object),
        "parent_session_id": None, "req_idx": req, "turn_idx": turn, "kind": kind, "t_abs": np.nan,
        "t_rel": t_rel, "in_tokens": draw(d["in_tokens"].to_numpy()).astype(np.int64), "new_tokens": None,
        "cached_tokens_reported": None, "out_tokens": draw(d["out_tokens"].to_numpy()).astype(np.int64),
        "hash_ids": None, "block_size": None, "gap_before_s": np.where(first, np.nan, gap),
        "tool_names": draw(d["tool_names"].to_numpy()) if "tool_names" in d else None, "tool_latency_s": None,
        "is_error": None, "latency_s": lat})
    if "model" in d:
        out["model"] = np.repeat(draw(d["model"].to_numpy())[first], lens)
    if "turn_idx" not in d or d["turn_idx"].isna().all():  # the source has no turn labels (Weka): the anchor cannot invent them
        out["turn_idx"] = None
    return out


# -------------------------------------------------------------------- decision rule
NOVELTY_LOW, NOVELTY_HIGH = 0.5, 2.0


def summary_table(long: pd.DataFrame, variant: str, floor: str = "floor", replay: str = "replay",
                  bad: str = "bad") -> pd.DataFrame:
    """Per-metric means over split x seed for ``variant`` and the anchors, the yardstick and a verdict.

    ``long`` has columns variant, split, seed, metric, value. ``sd`` is the standard deviation of
    the FLOOR over splits (one value per split; ddof=1): the "one split/seed sd" of the rule.
      good     variant mean <= floor mean + sd
      bad      otherwise, if variant mean >= bad-anchor mean (no better than the bad anchor)
      neutral  in between
      n/a      the metric is undefined for this data (NaN)
    A trailing ``*`` marks a metric on which the bad anchor itself is within one sd of the floor
    (an i.i.d. per-request sampler gets it right by construction, e.g. the pooled prompt-length
    marginal): there "bad*" means worse than i.i.d. sampling, and no "neutral" zone exists.
    Novelty metrics have no floor; novelty_median_ratio gets memorizing (< 0.5) / ok / implausible (> 2).
    """
    g = long.groupby(["variant", "metric"])["value"]
    mean = g.mean().unstack(0)
    own_sd = g.std().unstack(0)
    fl = long[long["variant"] == floor].drop_duplicates(["split", "metric"])
    sd = fl.groupby("metric")["value"].std()
    order = [m for m in METRICS if m in mean.index] + [m for m in mean.index if m not in METRICS]
    t = pd.DataFrame({"level": [METRICS.get(m, "?") for m in order]}, index=order)
    for name, col in ((floor, "floor"), (replay, "replay"), (bad, "bad")):
        t[col] = mean[name].reindex(order) if name in mean else np.nan
    t["sd"] = sd.reindex(order)
    col = variant if variant not in (floor, replay, bad) else f"{variant}*"
    t[col] = mean[variant].reindex(order)
    t["run_sd"] = own_sd[variant].reindex(order)
    v = []
    for m in order:
        x, f, s, b = t.loc[m, col], t.loc[m, "floor"], t.loc[m, "sd"], t.loc[m, "bad"]
        if METRICS.get(m) == "novelty":
            v.append("" if m != "novelty_median_ratio" or x != x else
                     "memorizing" if x < NOVELTY_LOW else "implausible" if x > NOVELTY_HIGH else "ok")
        elif x != x or f != f:
            v.append("n/a")
        else:
            star = "*" if b == b and b <= f + np.nan_to_num(s) else ""
            v.append(("good" if x <= f + np.nan_to_num(s) else "bad" if b == b and x >= b else "neutral") + star)
    t["verdict"] = v
    return t


def improvement(long: pd.DataFrame, a: str, b: str, target: str | None = None, floor: str = "floor") -> tuple:
    """Improvement rule for variant ``b`` over ``a``.

    A metric improves (worsens) when its mean over split x seed drops (rises) by more than one sd,
    the floor's sd over splits (same yardstick as the verdicts). ``b`` improves on ``target`` iff the
    target improves and no other metric worsens. Without a target, every improved metric is a
    candidate target and the same no-worsening condition applies. Novelty metrics are reported
    but are not errors, so they never count as improved or worsened.
    Returns (table, verdict string).
    """
    t = pd.DataFrame({"level": pd.Series(METRICS)})
    for v in (a, b):
        t[v] = long[long["variant"] == v].groupby("metric")["value"].mean()
    fl = long[long["variant"] == floor].drop_duplicates(["split", "metric"])
    t["sd"] = fl.groupby("metric")["value"].std()
    t["delta"] = t[b] - t[a]
    err = t["level"] != "novelty"
    t["change"] = np.where(~err | t["delta"].isna() | t["sd"].isna(), "",
                           np.where(t["delta"] < -t["sd"], "improved",
                                    np.where(t["delta"] > t["sd"], "worsened", "same")))
    t = t.dropna(subset=[a, b], how="all")
    worse = list(t.index[t["change"] == "worsened"])
    better = list(t.index[t["change"] == "improved"])
    if target is not None:
        if target not in t.index:
            raise KeyError(target)
        ok = t.loc[target, "change"] == "improved" and not [m for m in worse if m != target]
        verdict = (f"{b} IMPROVES on {target} over {a}" if ok else
                   f"{b} does NOT improve on {target} over {a}: target {t.loc[target, 'change'] or 'n/a'}; "
                   f"worsened: {worse or 'none'}")
    else:
        ok = bool(better) and not worse
        verdict = (f"{b} IMPROVES over {a} on {better}" if ok else
                   f"{b} does NOT improve over {a}: improved {better or 'none'}; worsened {worse or 'none'}")
    return t, verdict
