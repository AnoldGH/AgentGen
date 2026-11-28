"""Block-level prefix-cache simulator (CONTRACT.md).

    simulate(df, mode="infinite"|"lru"|"ttl", capacity_blocks=None, ttl_s=None,
             scope="session"|"root"|"global", block_size=64, ...) -> per-request DataFrame
             [hit_blocks, total_blocks, hit_tokens, in_tokens] (index aligned with df)

Model
-----
* A request's prompt is its `hash_ids` list (one id per block of `block_size` tokens; the last block
  may be partial). The cache stores block ids keyed by (scope group, hash_id).
* Prefix semantics (default, `prefix=True`, = vLLM/SGLang automatic prefix caching): a request hits
  the longest run of LEADING blocks that are cached; everything after the first miss is recomputed.
  `prefix=False` counts every cached block (block-set semantics; upper bound).
* After the lookup, ALL blocks of the request are inserted / refreshed (the request computed them).
  Output tokens are not inserted (traces do not give their hash ids; they show up as new blocks of the
  next request). hit_tokens = min(hit_blocks * block_size, in_tokens).
* Modes
    infinite : a block, once inserted, is cached forever.
    ttl      : a block is cached if (lookup time - last refresh time) <= ttl_s. Refresh time is the
               request END (t + latency_s) when `refresh="end"` and latency_s is known, else the request
               start. With refresh="end" the age seen by request k+1 for blocks of request k is exactly
               gap_before_s, i.e. the idle gap -- the semantics of TraceLab's eviction-time sweep and of
               provider TTL caches (Anthropic 5 min / 1 h).
    lru      : capacity `capacity_blocks` per scope group, least-recently-used eviction at REQUEST
               granularity: all blocks touched by one request share one recency stamp, and eviction
               removes whole stamps oldest-first until the resident set fits (so occupancy <= capacity;
               exact block-level LRU differs only in how it splits the oldest request's blocks).
* Scopes
    session : one cache per session_id (no cross-session reuse). Clock = t_rel.
    root    : one cache per root session (parent_session_id if set else session_id), so subagent
              children can hit the parent's blocks. Clock = t_root_rel if present else t_rel.
    global  : one cache for the whole frame, requests processed in t_abs order (t_abs required).
              Within a session the order is forced to req_idx order (cummax of t_abs).
  Under infinite/ttl and without cross-session id sharing, session and global give identical hits;
  they differ for LRU (capacity contention) and for sources with shared ids (Mooncake, Bailian).

Synthesized ids
---------------
`synthesize_hash_ids(df, mode)` builds per-session prefix chains for traces without content hashes
(TraceLab, Copilot-Azure). Assumption: a session is a single growing context. Request k reuses the
first `r_k` tokens of request k-1's prompt (whole blocks only) and appends fresh blocks for the rest:
    mode="reported": r_k = cached_tokens_reported (else in_tokens - new_tokens, else 0). Reproduces the
                     DEPLOYED cache's hits (circular as a validation of TTL effects; useful as a check).
    mode="logical" : r_k = in_tokens[k-1] if in_tokens[k] >= in_tokens[k-1] (append-only growth: the whole
                     previous prompt is a prefix of this one), else (context shrank: compaction, context
                     edit, branch) r_k = min(reported reuse, in_tokens[k]). This is the reuse a cache that
                     never evicts would see. The previous request's OUTPUT is treated as fresh (no hash
                     ids for outputs), which understates ideal reuse by ~sum(out)/sum(in) (<1% for agents).
    First request of a session: no reuse (cross-session sharing is not recoverable).
Ids are dense ints, unique across sessions. For big traces pass `synth=` to `simulate` instead: ids
are then generated on the fly per session and never materialized for the whole frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["simulate", "synthesize_hash_ids", "token_weighted_hit_ratio", "hit_by_step",
           "hit_vs_gap", "summary", "DEFAULT_GAP_BINS"]

DEFAULT_GAP_BINS = [-np.inf, 1, 10, 30, 60, 120, 300, 600, 1200, 1800, 3600, 4 * 3600, np.inf]


# ----------------------------------------------------------------------------- synthesis
def _sorted(df):
    return df.sort_values(["session_id", "req_idx"], kind="stable")


def _synth_plan(d: pd.DataFrame, mode: str, bs: int):
    """Vectorized per-row (reuse_blocks, n_blocks, base) for rows sorted by session, req_idx."""
    if mode not in ("logical", "reported"):
        raise ValueError("mode must be 'logical' or 'reported'")
    inn = d["in_tokens"].to_numpy(dtype=np.float64)
    sid = d["session_id"].to_numpy()
    first = np.ones(len(d), dtype=bool)
    first[1:] = sid[1:] != sid[:-1]
    prev_in = np.empty_like(inn)
    prev_in[1:] = inn[:-1]
    prev_in[first] = 0.0
    rep = d["cached_tokens_reported"].astype("float64").to_numpy() if "cached_tokens_reported" in d else np.full(len(d), np.nan)
    if "new_tokens" in d:
        alt = inn - d["new_tokens"].astype("float64").to_numpy()
        rep = np.where(np.isnan(rep), alt, rep)
    rep = np.nan_to_num(rep, nan=0.0)
    if mode == "reported":
        r = rep
    else:
        r = np.where(inn >= prev_in, prev_in, np.minimum(rep, inn))
    r = np.where(first, 0.0, r)
    n = np.ceil(inn / bs).astype(np.int64)
    rb = (np.minimum(r, prev_in) // bs).astype(np.int64)
    rb = np.minimum(rb, n)
    fresh = n - rb
    # per-session base offsets so ids are dense and unique across sessions
    grp = np.cumsum(first) - 1
    tot = np.bincount(grp, weights=fresh).astype(np.int64)
    base_s = np.concatenate([[0], np.cumsum(tot)[:-1]])
    return rb, n, fresh, base_s[grp], first


class _Chain:
    """On-the-fly chain generator; call next(i) in req order within each session."""

    def __init__(self, rb, fresh, base, first):
        self.rb, self.fresh, self.base, self.first = rb, fresh, base, first
        self.prev = {}   # session code -> previous ids
        self.cnt = {}

    def ids(self, i, s):
        if self.first[i]:
            prev = np.zeros(0, np.int64)
            c = 0
        else:
            prev = self.prev[s]
            c = self.cnt[s]
        f = int(self.fresh[i])
        new = np.arange(c, c + f, dtype=np.int64) + self.base[i]
        out = np.concatenate([prev[: self.rb[i]], new])
        self.prev[s] = out
        self.cnt[s] = c + f
        return out

    def drop(self, s):
        self.prev.pop(s, None)
        self.cnt.pop(s, None)


def synthesize_hash_ids(df: pd.DataFrame, mode: str = "logical", block_size: int = 64) -> pd.DataFrame:
    """Return a copy of df with synthesized `hash_ids` / `block_size` (see module docstring)."""
    d = _sorted(df)
    rb, n, fresh, base, first = _synth_plan(d, mode, block_size)
    ch = _Chain(rb, fresh, base, first)
    sc = pd.factorize(d["session_id"])[0]
    ids = [ch.ids(i, sc[i]) for i in range(len(d))]
    out = df.copy()
    out["hash_ids"] = pd.Series(ids, index=d.index, dtype=object).reindex(df.index)
    out["block_size"] = block_size
    return out


# ----------------------------------------------------------------------------- simulation
def _run(ids_list, t_look, t_touch, mode, ttl, cap, prefix, nkeys):
    m = len(ids_list)
    hit = np.full(m, -1, dtype=np.int64)
    tot = np.full(m, -1, dtype=np.int64)
    if mode == "lru":
        last = np.full(nkeys, -1, dtype=np.int64)
        count = np.zeros(m + 1, dtype=np.int64)
        p, S = 0, 0
    else:
        last = np.full(nkeys, -np.inf)
    for i in range(m):
        ids = ids_list[i]
        if ids is None:
            continue
        nb = len(ids)
        tot[i] = nb
        if nb == 0:
            hit[i] = 0
            continue
        lv = last[ids]
        if mode == "infinite":
            ok = lv > -np.inf
        elif mode == "ttl":
            ok = (t_look[i] - lv) <= ttl
        else:
            ok = lv >= p
        if prefix:
            hit[i] = nb if ok.all() else int(np.argmin(ok))
        else:
            hit[i] = int(ok.sum())
        if mode == "lru":
            u = np.unique(ids)
            old = last[u]
            live = old >= p
            S += int(np.count_nonzero(~live))
            if live.any():
                np.subtract.at(count, old[live], 1)
            count[i] += len(u)
            last[u] = i
            while S > cap and p <= i:
                S -= count[p]
                p += 1
        else:
            last[ids] = np.maximum(lv, t_touch[i])
    return hit, tot


def _times(d, col, refresh):
    t = d[col].to_numpy(dtype=np.float64)
    if refresh == "end" and "latency_s" in d:
        lat = d["latency_s"].to_numpy(dtype=np.float64)
        return t, np.where(np.isnan(lat), t, t + np.maximum(lat, 0))
    return t, t


def simulate(df: pd.DataFrame, mode: str = "infinite", capacity_blocks: int | None = None,
             ttl_s: float | None = None, scope: str = "session", block_size: int = 64,
             prefix: bool = True, refresh: str = "end", synth: str | None = None) -> pd.DataFrame:
    """Simulate a prefix cache over df. See module docstring.

    synth: None (use df.hash_ids) or "logical"/"reported" (generate chains on the fly with
           synthesize_hash_ids semantics at `block_size`).
    """
    if mode not in ("infinite", "ttl", "lru"):
        raise ValueError(mode)
    if mode == "ttl" and ttl_s is None:
        raise ValueError("ttl mode needs ttl_s")
    if mode == "lru" and not capacity_blocks:
        raise ValueError("lru mode needs capacity_blocks")
    if scope not in ("session", "root", "global"):
        raise ValueError(scope)

    d = _sorted(df)
    bs_row = d["block_size"].astype("float64").fillna(block_size).to_numpy() if ("block_size" in d and synth is None) \
        else np.full(len(d), float(block_size))
    sc = pd.factorize(d["session_id"])[0]

    if synth is not None:
        rb, _, fresh, base, first = _synth_plan(d, synth, block_size)
        chain = _Chain(rb, fresh, base, first)
        get = None
    else:
        hv = d["hash_ids"].to_numpy() if "hash_ids" in d else np.full(len(d), None)
        get = lambda i: (None if hv[i] is None or (isinstance(hv[i], float)) else np.asarray(hv[i], dtype=np.int64))

    hit = np.full(len(d), -1, dtype=np.int64)
    tot = np.full(len(d), -1, dtype=np.int64)

    if scope == "global":
        if d["t_abs"].isna().any():
            raise ValueError("global scope needs t_abs on every row")
        tsort = d.groupby("session_id", sort=False)["t_abs"].cummax().to_numpy()
        order = np.lexsort((d["req_idx"].to_numpy(), sc, tsort))
        t_look, t_touch = _times(d, "t_abs", refresh)
        if synth is not None:
            # chains must be generated in req order inside each session: tsort is non-decreasing in
            # req order and lexsort breaks ties by req_idx, so `order` respects that.
            ids_list = [chain.ids(i, sc[i]) for i in order]
            nkeys = int(fresh.sum())
            h, t = _run(ids_list, t_look[order], t_touch[order], mode, ttl_s, capacity_blocks, prefix, nkeys)
        else:
            raw = [get(i) for i in order]
            lens = np.array([0 if x is None else len(x) for x in raw])
            flat = np.concatenate([x for x in raw if x is not None and len(x)]) if lens.sum() else np.zeros(0, np.int64)
            inv, uniq = pd.factorize(flat)
            offs = np.concatenate([[0], np.cumsum(lens)])
            ids_list = [None if raw[j] is None else inv[offs[j]:offs[j + 1]] for j in range(len(raw))]
            del flat
            h, t = _run(ids_list, t_look[order], t_touch[order], mode, ttl_s, capacity_blocks, prefix, len(uniq))
        hit[order], tot[order] = h, t
    else:
        if scope == "root":
            root = d["parent_session_id"].astype(object).where(d["parent_session_id"].notna(), d["session_id"]) \
                if "parent_session_id" in d else d["session_id"]
            col = "t_root_rel" if ("t_root_rel" in d and d["t_root_rel"].notna().all()) else "t_rel"
            gkey = pd.factorize(root)[0]
        else:
            col = "t_rel"
            gkey = sc
        t_look, t_touch = _times(d, col, refresh)
        groups = pd.Series(np.arange(len(d))).groupby(gkey, sort=False).indices
        for g, idx in groups.items():
            idx = np.asarray(idx)
            if scope == "root":  # time order within root group, req order within each session
                ts = pd.Series(t_look[idx]).groupby(sc[idx]).cummax().to_numpy()
                idx = idx[np.lexsort((d["req_idx"].to_numpy()[idx], sc[idx], ts))]
            if synth is not None:
                raw = [chain.ids(i, sc[i]) for i in idx]
                for s in np.unique(sc[idx]):
                    chain.drop(s)
            else:
                raw = [get(i) for i in idx]
            lens = np.array([0 if x is None else len(x) for x in raw])
            if lens.sum() == 0:
                h = np.where([x is None for x in raw], -1, 0)
                hit[idx], tot[idx] = h, np.where([x is None for x in raw], -1, lens)
                continue
            if synth is not None and scope == "session":
                # synthesized ids of one session are already dense: base .. base + fresh_total - 1
                b0 = int(base[idx[0]])
                ids_list = [x - b0 for x in raw]
                nk = int(fresh[idx].sum())
            else:
                flat = np.concatenate([x for x in raw if x is not None and len(x)])
                inv, uniq = pd.factorize(flat)
                offs = np.concatenate([[0], np.cumsum(lens)])
                ids_list = [None if raw[j] is None else inv[offs[j]:offs[j + 1]] for j in range(len(raw))]
                nk = len(uniq)
                del flat
            h, t = _run(ids_list, t_look[idx], t_touch[idx], mode, ttl_s, capacity_blocks, prefix, nk)
            hit[idx], tot[idx] = h, t

    inn = d["in_tokens"].to_numpy(dtype=np.float64)
    hb = np.where(hit < 0, np.nan, hit).astype(np.float64)
    tb = np.where(tot < 0, np.nan, tot).astype(np.float64)
    res = pd.DataFrame({"hit_blocks": hb, "total_blocks": tb,
                        "hit_tokens": np.minimum(hb * bs_row, inn), "in_tokens": inn}, index=d.index)
    return res.reindex(df.index)


# ----------------------------------------------------------------------------- summaries
def token_weighted_hit_ratio(res: pd.DataFrame) -> float:
    m = res["hit_tokens"].notna()
    return float(res.loc[m, "hit_tokens"].sum() / res.loc[m, "in_tokens"].sum())


def _ratio_table(key, res, name):
    m = res["hit_tokens"].notna() & pd.Series(key, index=res.index).notna()
    g = pd.DataFrame({name: pd.Series(key, index=res.index)[m], "h": res.hit_tokens[m],
                      "n": res.in_tokens[m]})
    g["r"] = g.h / g.n.where(g.n > 0)
    out = g.groupby(name, observed=True).agg(requests=("h", "size"), hit_tokens=("h", "sum"),
                                             in_tokens=("n", "sum"), mean_request_hit=("r", "mean"))
    out["token_hit_ratio"] = out.hit_tokens / out.in_tokens
    out["token_share"] = out.in_tokens / out.in_tokens.sum()
    return out


def step_position(df: pd.DataFrame) -> pd.Series:
    """0-based position of a request inside its turn (inside its session if turn_idx is null)."""
    t = df["turn_idx"] if "turn_idx" in df else pd.Series(np.nan, index=df.index)
    key = [df["session_id"], t.fillna(-1)]
    first = df.groupby(key, sort=False)["req_idx"].transform("min")
    return (df["req_idx"] - first).astype("int64")


def hit_by_step(df: pd.DataFrame, res: pd.DataFrame, max_pos: int = 20) -> pd.DataFrame:
    """Token-weighted hit ratio by step position within turn (positions >= max_pos pooled)."""
    pos = step_position(df).clip(upper=max_pos)
    return _ratio_table(pos, res, "step_pos")


def hit_vs_gap(df: pd.DataFrame, res: pd.DataFrame, bins=None) -> pd.DataFrame:
    """Token-weighted hit ratio binned by gap_before_s (previous end -> this start, seconds)."""
    bins = DEFAULT_GAP_BINS if bins is None else bins
    cut = pd.cut(df["gap_before_s"], bins=bins, right=True)
    return _ratio_table(cut, res, "gap_bin")


def summary(df: pd.DataFrame, res: pd.DataFrame) -> dict:
    out = {"token_hit_ratio": token_weighted_hit_ratio(res),
           "mean_request_hit": float((res.hit_tokens / res.in_tokens.where(res.in_tokens > 0)).mean())}
    if "kind" in df:
        k = _ratio_table(df["kind"].astype(object), res, "kind")
        out.update({f"token_hit_ratio[{i}]": float(v) for i, v in k.token_hit_ratio.items()})
    return out
