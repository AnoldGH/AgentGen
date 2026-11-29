"""W5: prefix (KV-cache) structure for generated sessions.

A skeleton session has calls with sizes, kinds and gaps but no ``hash_ids``. ``fill`` writes them,
either by transplanting the prefix pattern of a similar real Weka session (path "matched") or with
the frozen simulated chain ``agentgen.gen.common.iter_prefix_chains`` (path "simulated").
Findings, thresholds and the evaluation are in ``experiments/sessions/FILL_NOTES.md``
(``python -m experiments.sessions.fill_validate``).

    pool = build_pool(weka_df)                          # patterns relative to sizes, no raw ids
    pool_id, dist = match(skeleton, pool, rng)          # one of the k nearest pool sessions
    filled = fill(skeleton, pool, rng)                  # one session
    filled = fill_tree(root, children, pool, rng)       # root + its subagent sessions
    filled = fill_sessions(sessions, pool, rng)         # many trees, one id namespace per root

Pattern (what the pool stores)
------------------------------
Weka hash lists form a trie: whenever a call shares its first m blocks with the cache, one earlier
call has exactly those m blocks as its own first m (checked on all 91,540 such calls, no
exception). A session's prefix structure is therefore fully described, per call j, by

    n[j]       number of 64-token blocks of the prompt
    ref[j]     the earlier call of the same session it shares its longest prefix with (-1: none)
    shared[j]  length of that shared prefix; n[j] - shared[j] new blocks follow
    xkind[j], xshared[j]   for subagent sessions: a longer prefix shared with a call of a sibling
               (1) or of the parent (2), and its length (0: none)

and replaying ``hash[j] = hash[ref[j]][:shared[j]] + fresh ids`` reproduces every prefix-cache hit
of the real session exactly (``replay_pattern``; tested).

Call types (computed from sizes only, so both sides have them): SIDE = prompt under ``side_tokens``
(8,000) and under a quarter of the session's largest prompt (title/summary helper calls); the other
calls are "main" calls and are typed against the PREVIOUS MAIN call: FIRST (none), GROW (not
smaller), TRIM (smaller by under 1%), DIP (smaller, at least half), DROP (less than half), and RESUME (not smaller than the
previous main call, which was under 90% of the largest main prompt so far, and back at or above
that largest prompt: the main chain coming back after a smaller one-off prompt).

Alignment rule (``align="type"``, the default)
-----------------------------------------------
Skeleton call k (type T, relative position (k + 0.5) / K) takes the pattern of the pool call of
the SAME type T whose relative position (j + 0.5) / J is nearest. With more skeleton calls than
pool calls (stretch K / J > 1) pool calls are used several times; with fewer, some are skipped.
When one pool GROW call is the partner of several skeleton GROW calls, only the copy nearest in
position takes its pattern and the others extend the chain with fresh blocks (whole previous main
prompt kept; ``stretch_mode="once"``; "replicate" applies the pattern to every copy). The pattern
is applied in relative terms:

    reference  the pool call's ref is described as "the lag-th most recent earlier call of class
               main / side", or, when it is not the previous main call but is the largest main
               call so far, as "the high-water call"; the skeleton call refers to the same thing
               among its own earlier calls (the earliest one if there are fewer than lag; none ->
               fresh prompt)
    shared     min(n_k, n_ref) if the pool call kept its whole reference or was itself a prefix of
               it; otherwise round(f * n_ref) capped at n_k, with f = shared[j] / n[ref[j]]
    cross      a child call whose pool call shared g = xshared / n of its prompt with a sibling
               shares round(g * n_k) blocks with the latest main call of another child of the
               same root (if one has been issued); "parent" shares the same absolute number of
               blocks with the parent's latest main call. Whichever of own/cross is longer wins.
    no partner if the pool session has no call of type T: SIDE and FIRST are fresh, GROW keeps
               the previous main prompt, RESUME the high-water prompt, TRIM, DIP and DROP follow the
               simulated rule against the previous main call (counted in
               ``provenance["fill_default_calls"]``).

List lengths are always ceil(in_tokens / 64) of the skeleton's own sizes. ``align="position"`` is
the naive variant kept for the ablation: same relative position regardless of type, same lag in
calls.

Ids
---
``(namespace << 32) | local counter``, one namespace per root tree (>= 1), so two generated trees
never share a block by accident. ``shared_prefix_tokens`` gives every fresh main chain of every
ROOT session the same leading blocks (namespace 0, ids 0..B-1: a common system prompt);
``shared_child_prefix_tokens`` does the same for fresh main chains of child sessions (ids
2**31..). Both default to 0.

Fallback
--------
A session takes the simulated chain when the pool is empty for its kind, when the match distance
exceeds ``max_distance``, or when the stretch K / J is outside [min_stretch, max_stretch].
``provenance`` records ``fill`` ("matched" | "simulated"), ``fill_reason``, ``pool_id``,
``distance``, ``stretch``, ``fill_default_calls``, ``namespace``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ..gen.common import iter_prefix_chains
from .types import Session

BLOCK = 64
SIDE_TOKENS = 8000
SIDE, FIRST, GROW, DIP, DROP, RESUME, TRIM = 0, 1, 2, 3, 4, 5, 6
TYPE_NAMES = ("side", "first", "grow", "dip", "drop", "resume", "trim")
TRIM_RATIO = 0.99
RESUME_RATIO = 0.9
N_TYPES = len(TYPE_NAMES)
X_NONE, X_SIBLING, X_PARENT = 0, 1, 2
#: matching features; log10(1 + x) for the first four, linear for the others
MATCH_FEATURES = ("calls", "new_tokens_med", "prompt_med", "duration_s", "side_share", "shrink_share",
                  "has_children")
_LOG = {"calls", "new_tokens_med", "prompt_med", "duration_s"}
CHILD_PREFIX_BASE = 1 << 31


@dataclass
class FillConfig:
    """Options of ``fill``. Thresholds: see FILL_NOTES.md."""
    k: int = 5                       # sample uniformly among the k nearest pool sessions
    max_distance: float = 3.0        # RMS z-score distance above which the session is simulated
    max_stretch: float = 8.0         # stretch K / J above which the session is simulated
    min_stretch: float = 1 / 16      # ... and below which it is
    align: str = "type"              # "type" | "position"
    stretch_mode: str = "once"       # "once" | "replicate": see ``primary_copies``
    shared_prefix_tokens: int = 0
    shared_child_prefix_tokens: int = 0
    force: str | None = None         # None | "matched" | "simulated" | "random" (evaluation anchors)
    features: tuple = MATCH_FEATURES
    partners: dict | None = None     # {skeleton session id: pool id}: impose the partner (evaluation sweeps)


# ------------------------------------------------------------------------------ helpers
def n_blocks(in_tokens) -> np.ndarray:
    """ceil(in_tokens / 64) as int64."""
    return np.ceil(np.asarray(in_tokens, dtype=float) / BLOCK).astype(np.int64)


def call_types(nb, side_tokens: int = SIDE_TOKENS) -> np.ndarray:
    """Type of every call from the prompt sizes in blocks (see module docstring)."""
    nb = np.asarray(nb, dtype=np.int64)
    typ = np.empty(len(nb), dtype=np.int8)
    if len(nb) == 0:
        return typ
    side_max = min(side_tokens / BLOCK, 0.25 * float(nb.max()))
    prev, high = -1, -1
    for i, n in enumerate(nb.tolist()):
        if n < side_max:
            typ[i] = SIDE
            continue
        if prev < 0:
            typ[i] = FIRST
        elif n < prev:
            typ[i] = TRIM if n >= TRIM_RATIO * prev else DIP if n >= 0.5 * prev else DROP
        else:
            typ[i] = RESUME if (prev < RESUME_RATIO * high and high <= n) else GROW
        prev, high = n, max(high, n)
    return typ


def _high_water(nb, typ) -> np.ndarray:
    """For every call, the index of the largest main call before it (the latest on ties), -1 if none."""
    out = np.full(len(nb), -1, np.int64)
    best, at = -1, -1
    for i in range(len(nb)):
        out[i] = at
        if typ[i] != SIDE and nb[i] >= best:
            best, at = nb[i], i
    return out


def _logical_new(nb: np.ndarray) -> np.ndarray:
    """Logical new blocks of the calls after the first: growth, or the whole prompt after a shrink."""
    d = np.diff(nb)
    return np.where(d >= 0, d, nb[1:])


def _features(nb: np.ndarray, typ: np.ndarray, duration_s: float, has_children: float) -> dict:
    k = len(nb)
    main = typ != SIDE
    return {"calls": float(k),
            "new_tokens_med": float(np.median(_logical_new(nb))) * BLOCK if k > 1 else np.nan,
            "prompt_med": float(np.median(nb)) * BLOCK if k else np.nan,
            "duration_s": float(duration_s),
            "side_share": float((~main).mean()) if k else np.nan,
            "shrink_share": float(np.isin(typ, (DIP, DROP, TRIM)).sum() / max(main.sum(), 1)),
            "has_children": float(has_children)}


def _vec(feats: dict, names) -> np.ndarray:
    out = np.empty(len(names))
    for i, f in enumerate(names):
        v = feats.get(f, np.nan)
        v = np.nan if v is None else float(v)
        out[i] = np.log10(1.0 + max(v, 0.0)) if (f in _LOG and v == v) else v
    return out


def session_clock(s: Session) -> np.ndarray:
    """Call start times on the session's own closed-loop clock (the rule of ``types.to_unified``)."""
    t = np.zeros(len(s.calls))
    acc, lat_prev = 0.0, 0.0
    for j, c in enumerate(s.calls):
        if j:
            acc += lat_prev + c.gap_before_s
        lat_prev = c.latency_s if c.latency_s is not None and c.latency_s > 0 else 0.0
        t[j] = max(acc, 0.0)
    return t


def skeleton_features(s: Session, has_children: bool | None = None, side_tokens: int = SIDE_TOKENS) -> dict:
    """The matching features of a skeleton session (same definitions as for pool sessions)."""
    nb = n_blocks([c.in_tokens for c in s.calls])
    t = session_clock(s)
    last = s.calls[-1].latency_s if s.calls else None
    dur = (t[-1] + (last if last is not None and last > 0 else 0.0)) if len(t) else np.nan
    if has_children is None:
        ch = s.features.get("children", np.nan) if s.features else np.nan
        has_children = any(c.spawns for c in s.calls) or (ch == ch and ch > 0)
    return _features(nb, call_types(nb, side_tokens), dur, bool(has_children))


# --------------------------------------------------------------------------------- pool
@dataclass
class PoolEntry:
    """Prefix pattern of one real session, relative to its own sizes (no raw ids)."""
    id: str
    root: str
    is_child: bool
    firstborn: bool                 # child session with no earlier sibling to share with
    n: np.ndarray                   # blocks per call
    ref: np.ndarray                 # session-local index of the reference call, -1 = none
    shared: np.ndarray              # leading blocks shared with ``ref``
    xkind: np.ndarray               # X_NONE | X_SIBLING | X_PARENT
    xshared: np.ndarray             # leading blocks shared with that sibling/parent call (> shared)
    feats: dict = field(default_factory=dict)
    typ: np.ndarray | None = None   # derived by ``_derive``
    rclass: np.ndarray | None = None  # class of the reference: -1 none, 0 side, 1 main, 2 high-water call
    lag: np.ndarray | None = None   # the reference is the lag-th most recent earlier call of that class
    lag_calls: np.ndarray | None = None  # the same counted in calls of any class

    @property
    def new(self) -> np.ndarray:
        """New blocks that follow the shared prefix (session scope)."""
        return self.n - self.shared

    def _derive(self, side_tokens: int):
        self.typ = call_types(self.n, side_tokens)
        j = np.arange(len(self.n))
        has = self.ref >= 0
        r = np.where(has, self.ref, 0)
        main = self.typ != SIDE
        cm = np.concatenate([[0], np.cumsum(main)])      # main calls with index < x
        cs = np.concatenate([[0], np.cumsum(~main)])
        self.rclass = np.where(has, main[r].astype(np.int8), -1).astype(np.int8)
        self.lag = np.where(has, np.where(main[r], cm[j] - cm[r], cs[j] - cs[r]), 0).astype(np.int32)
        hw = _high_water(self.n, self.typ)
        self.rclass[has & (self.lag > 1) & (self.rclass == 1) & (hw == self.ref)] = 2
        self.lag_calls = np.where(has, j - r, 0).astype(np.int32)
        self._by_type = {}
        pos = (j + 0.5) / max(len(j), 1)
        for t in range(N_TYPES):
            idx = np.flatnonzero(self.typ == t)
            self._by_type[t] = (idx, pos[idx])


@dataclass
class Pool:
    entries: list
    side_tokens: int = SIDE_TOKENS
    features: tuple = MATCH_FEATURES
    sib_share: float = 0.9          # median share of a child's first main prompt shared with a sibling
    stats: dict = field(default_factory=dict)   # kind -> (index array, raw matrix, mean, sd)

    def __post_init__(self):
        self.by_id = {e.id: i for i, e in enumerate(self.entries)}
        for kind, flag in (("root", False), ("child", True)):
            idx = np.array([i for i, e in enumerate(self.entries) if e.is_child == flag], dtype=np.int64)
            X = np.array([_vec(self.entries[i].feats, self.features) for i in idx]).reshape(len(idx), len(self.features))
            if len(idx):
                ok = ~np.isnan(X)
                cnt = np.maximum(ok.sum(axis=0), 1)
                mu = np.where(ok, X, 0.0).sum(axis=0) / cnt
                sd = np.sqrt(np.where(ok, (X - mu) ** 2, 0.0).sum(axis=0) / cnt)
            else:
                mu = sd = np.zeros(len(self.features))
            self.stats[kind] = (idx, X, mu, sd)

    def __len__(self):
        return len(self.entries)

    def entry(self, pool_id: str) -> PoolEntry:
        return self.entries[self.by_id[pool_id]]

    def distances(self, feats: dict, is_child: bool, features=None) -> tuple:
        """(entry indices, distance to each): RMS over the usable features of the difference of
        z-scores. z = (x - pool mean) / pool sd, per kind (roots and children separately), x on
        log10(1 + .) for calls, new tokens, prompt and duration. A feature is skipped when its pool
        sd is 0 or when it is NaN on the skeleton; for a pool session where it is NaN the
        difference counts as 1 sd."""
        idx, X, mu, sd = self.stats["child" if is_child else "root"]
        if len(idx) == 0:
            return idx, np.zeros(0)
        use = np.array([f in (features or self.features) for f in self.features])
        x = _vec(feats, self.features)
        ok = use & (sd > 0) & ~np.isnan(x)
        if not ok.any():
            return idx, np.zeros(len(idx))
        dz = (X[:, ok] - x[ok]) / sd[ok]
        dz = np.where(np.isnan(dz), 1.0, dz)
        return idx, np.sqrt((dz * dz).mean(axis=1))


def extract_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Per-call prefix pattern of every session of a frame with real ``hash_ids``.

    Calls of one root tree (root + children) are visited in root-clock order (``t_root_rel``, else
    ``t_rel``; session order forced, as ``cachesim`` scope="root"). Columns: root, session_id,
    req_idx, local (position in the session), is_child, t, n, shared/ref (session scope: against
    earlier calls of the same session; ref = position within the session), xshared/xkind (longest
    prefix over the whole tree when it is longer and comes from another session), trie_ok (the
    reference really has the shared prefix as its own prefix)."""
    d = df.sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True)
    N = len(d)
    sid = d["session_id"].astype(object).to_numpy()
    par = d["parent_session_id"].astype(object).to_numpy() if "parent_session_id" in d else np.full(N, None)
    isch = np.array([p is not None and p == p for p in par], dtype=bool)
    root = np.where(isch, par, sid)
    tcol = "t_root_rel" if ("t_root_rel" in d and d["t_root_rel"].notna().all()) else "t_rel"
    t = d[tcol].to_numpy(dtype=float)
    hv = d["hash_ids"].to_numpy()
    first = np.ones(N, bool)
    first[1:] = sid[1:] != sid[:-1]
    local = np.arange(N) - np.maximum.accumulate(np.where(first, np.arange(N), 0))
    out = {k: np.zeros(N, np.int64) for k in ("n", "shared", "xshared")}
    out["ref"] = np.full(N, -1, np.int64)
    out["xkind"] = np.zeros(N, np.int8)
    ok = np.ones(N, bool)
    groups = pd.Series(np.arange(N)).groupby(root, sort=False).indices
    for r, rows in groups.items():
        rows = np.asarray(rows)
        sc = pd.factorize(sid[rows])[0]
        ts = pd.Series(t[rows]).groupby(sc).cummax().to_numpy()
        order = rows[np.lexsort((local[rows], sc, ts))]
        raw = [np.asarray(hv[i], dtype=np.int64) for i in order]
        lens = np.array([len(x) for x in raw])
        if lens.sum() == 0:
            continue
        inv, uniq = pd.factorize(np.concatenate(raw))
        offs = np.concatenate([[0], np.cumsum(lens)])
        owner = np.full(len(uniq), -1, np.int64)      # last visited call (position in ``order``) holding the block
        own = {}                                      # the same restricted to one session
        ids_of = []
        for p, i in enumerate(order):
            x = inv[offs[p]:offs[p + 1]]
            ids_of.append(x)
            out["n"][i] = len(x)
            if len(x) == 0:
                continue
            a = own.get(sid[i])
            if a is None:
                a = own[sid[i]] = np.full(len(uniq), -1, np.int64)
            seen = a[x] >= 0
            sh = len(x) if seen.all() else int(np.argmin(seen))
            if sh:
                q = int(a[x[sh - 1]])
                out["shared"][i], out["ref"][i] = sh, local[order[q]]
                ok[i] = np.array_equal(ids_of[q][:sh], x[:sh])
            seen = owner[x] >= 0
            xs = len(x) if seen.all() else int(np.argmin(seen))
            if xs > sh:
                q = int(owner[x[xs - 1]])
                out["xshared"][i] = xs
                out["xkind"][i] = X_PARENT if sid[order[q]] == r else X_SIBLING
                ok[i] &= np.array_equal(ids_of[q][:xs], x[:xs])
            owner[x] = p
            a[x] = p
    return pd.DataFrame({"root": root, "session_id": sid, "req_idx": d["req_idx"].to_numpy(), "local": local,
                         "is_child": isch, "t": t, **out, "trie_ok": ok})


def build_pool(weka_df: pd.DataFrame, side_tokens: int = SIDE_TOKENS, features=MATCH_FEATURES,
               patterns: pd.DataFrame | None = None) -> Pool:
    """Pool of transplantable prefix patterns, one entry per session (roots and children) of a
    unified frame with real ``hash_ids`` (Weka). ``patterns`` = ``extract_patterns(weka_df)`` if
    already computed (rows of sessions absent from ``weka_df`` are ignored)."""
    P = extract_patterns(weka_df) if patterns is None else patterns
    d = weka_df.sort_values(["session_id", "req_idx"], kind="stable")
    keep = set(d["session_id"].unique())
    if patterns is not None:
        P = P[P["session_id"].isin(keep)]
    lat = pd.to_numeric(d["latency_s"], errors="coerce").fillna(0.0).clip(lower=0).to_numpy(dtype=float) \
        if "latency_s" in d else np.zeros(len(d))
    t_rel = pd.to_numeric(d["t_rel"], errors="coerce").to_numpy(dtype=float)
    key = d["session_id"].astype(object).to_numpy()
    dur = (pd.Series(t_rel + lat).groupby(key).max() - pd.Series(t_rel).groupby(key).min()).to_dict()
    kids = P[P["is_child"]].groupby("root")["session_id"].nunique().to_dict()
    first_start = P.groupby("session_id", sort=False)["t"].min()
    ch = P[P["is_child"]].drop_duplicates("session_id")
    earliest = {}
    for r, g in ch.groupby("root"):
        earliest[r] = first_start.loc[g["session_id"]].idxmin()
    entries = []
    for sid, g in P.groupby("session_id", sort=False):
        child = bool(g["is_child"].iloc[0])
        root = g["root"].iloc[0]
        e = PoolEntry(id=sid, root=root, is_child=child, firstborn=child and earliest.get(root) == sid,
                      n=g["n"].to_numpy(np.int64), ref=g["ref"].to_numpy(np.int64),
                      shared=g["shared"].to_numpy(np.int64), xkind=g["xkind"].to_numpy(np.int8),
                      xshared=g["xshared"].to_numpy(np.int64))
        if not child:                       # a root's cross-session hits (0.01% of its blocks) are not transplanted
            e.xkind, e.xshared = np.zeros_like(e.xkind), np.zeros_like(e.xshared)
        e._derive(side_tokens)
        e.feats = _features(e.n, e.typ, dur.get(sid, np.nan), kids.get(sid, 0) > 0)
        entries.append(e)
    g = [e.xshared[j] / e.n[j] for e in entries if e.is_child
         for j in np.flatnonzero((e.typ == FIRST) & (e.xkind == X_SIBLING))]
    return Pool(entries, side_tokens, tuple(features), float(np.median(g)) if g else 0.9)


def replay_pattern(entries: list, namespace: int = 1) -> dict:
    """Rebuild hash lists from stored patterns alone: {session id: list of arrays}. This
    reproduces the session-scope hits of the real ids exactly; cross references need the tree
    context and are ignored here."""
    out, nxt = {}, namespace << 32
    for e in entries:
        hs = []
        for j in range(len(e.n)):
            sh = int(e.shared[j])
            head = hs[int(e.ref[j])][:sh] if sh else np.empty(0, np.int64)
            fresh = int(e.n[j]) - sh
            hs.append(np.concatenate([head, np.arange(nxt, nxt + fresh, dtype=np.int64)]))
            nxt += fresh
        out[e.id] = hs
    return out


# ----------------------------------------------------------------------------- matching
def match(session: Session, pool: Pool, rng: np.random.Generator, k: int = 5, has_children: bool | None = None,
          features=None, random: bool = False) -> tuple:
    """(pool_id, distance) of a pool session of the same kind (root / child) drawn uniformly among
    the ``k`` nearest (``Pool.distances``). ``random=True`` draws from the whole pool (anchor).
    Returns (None, inf) when the pool has no session of that kind."""
    feats = skeleton_features(session, has_children, pool.side_tokens)
    idx, dist = pool.distances(feats, session.parent_id is not None, features)
    if len(idx) == 0:
        return None, float("inf")
    if random:
        i = int(rng.integers(len(idx)))
    else:
        kk = min(max(int(k), 1), len(idx))
        near = np.argpartition(dist, kk - 1)[:kk]
        i = int(near[rng.integers(kk)])
    return pool.entries[idx[i]].id, float(dist[i])


def align_calls(typ: np.ndarray, entry: PoolEntry, how: str = "type") -> np.ndarray:
    """Pool call index for every skeleton call (-1: the pool session has no call of that type)."""
    K, J = len(typ), len(entry.n)
    pos = (np.arange(K) + 0.5) / max(K, 1)
    if how == "position":
        return np.minimum((pos * J).astype(np.int64), J - 1) if J else np.full(K, -1, np.int64)
    out = np.full(K, -1, np.int64)
    for t in range(N_TYPES):
        m = typ == t
        idx, p = entry._by_type[t]
        if not m.any() or len(idx) == 0:
            continue
        u = pos[m]
        hi = np.clip(np.searchsorted(p, u), 0, len(p) - 1)
        lo = np.clip(hi - 1, 0, len(p) - 1)
        out[m] = idx[np.where(np.abs(p[lo] - u) <= np.abs(p[hi] - u), lo, hi)]
    return out


def primary_copies(typ: np.ndarray, a: np.ndarray, entry: PoolEntry) -> np.ndarray:
    """True for the skeleton calls that take their pool call's pattern as it is. When a pool GROW
    call is the partner of several skeleton GROW calls (stretch > 1), only the one nearest in
    relative position is primary; with ``stretch_mode="once"`` the other copies simply continue
    the chain (whole previous main prompt), so that a one-off event of a short pool session (a
    fresh prompt, a large divergence) is not repeated on every copy. Calls of the other types are
    always primary: a side call, a dip or a drop of the skeleton is an event of its own."""
    K, J = len(typ), len(entry.n)
    prim = np.ones(K, bool)
    m = np.flatnonzero((typ == GROW) & (a >= 0))
    if len(m) == 0:
        return prim
    d = np.abs((m + 0.5) / K - (a[m] + 0.5) / max(J, 1))
    o = np.lexsort((d, a[m]))
    firsts = np.r_[True, a[m][o][1:] != a[m][o][:-1]]
    prim[m] = False
    prim[m[o][firsts]] = True
    return prim


# --------------------------------------------------------------------------- transplant
def _copy_session(s: Session) -> Session:
    return replace(s, calls=[replace(c, spawns=list(c.spawns)) for c in s.calls], features=dict(s.features),
                   provenance=copy.copy(s.provenance))


def _simulated(s: Session, start_id: int) -> tuple:
    """The frozen simulated chain for one session: (list of id arrays, ids used)."""
    df = pd.DataFrame({"session_id": [s.id] * len(s.calls), "in_tokens": [c.in_tokens for c in s.calls],
                       "new_tokens": [c.new_tokens for c in s.calls]})
    nb = n_blocks(df["in_tokens"].to_numpy())
    hs, top = [], start_id
    for chain, n in zip(iter_prefix_chains(df, BLOCK, start_id), nb):
        if len(chain):
            top = max(top, chain[-1] + 1)
        hs.append(np.asarray(chain[:n], dtype=np.int64))   # iter_prefix_chains gives 1 block to an empty prompt
    return hs, top - start_id


def fill_tree(root: Session, children, pool: Pool | None, rng: np.random.Generator, namespace: int = 1,
              cfg: FillConfig | None = None, **overrides) -> list:
    """Fill a root session and its child sessions; returns copies, root first, children in the
    given order. Each session is matched on its own (roots among pool roots, children among pool
    children) and may fall back on its own."""
    cfg = replace(cfg or FillConfig(), **overrides)
    if namespace < 1:
        raise ValueError("namespace must be >= 1 (0 holds the shared prefixes)")
    sess = [_copy_session(root)] + [_copy_session(c) for c in children]
    has_kids = len(sess) > 1
    plans = []
    for si, s in enumerate(sess):
        K = len(s.calls)
        nb = n_blocks([c.in_tokens for c in s.calls])
        plan = {"nb": nb, "path": "simulated", "reason": "forced", "pool_id": None, "dist": float("nan"),
                "stretch": float("nan"), "defaults": 0}
        if K and cfg.force != "simulated":
            if pool is None or len(pool) == 0:
                plan["reason"] = "empty_pool"
            else:
                hk = has_kids if si == 0 else False
                if cfg.partners and s.id in cfg.partners:      # imposed partner; its distance is still reported
                    pid = cfg.partners[s.id]
                    idx, dd = pool.distances(skeleton_features(s, hk, pool.side_tokens), si > 0 or
                                             s.parent_id is not None, cfg.features)
                    w = np.flatnonzero(idx == pool.by_id[pid])
                    dist = float(dd[w[0]]) if len(w) else float("nan")
                else:
                    pid, dist = match(s, pool, rng, cfg.k, has_children=hk, features=cfg.features,
                                      random=cfg.force == "random")
                if pid is None:
                    plan["reason"] = "empty_pool"
                else:
                    e = pool.entry(pid)
                    st = K / max(len(e.n), 1)
                    plan.update(pool_id=pid, dist=dist, stretch=st)
                    if cfg.force is None and dist > cfg.max_distance:
                        plan["reason"] = "distance"
                    elif cfg.force is None and not (cfg.min_stretch <= st <= cfg.max_stretch):
                        plan["reason"] = "stretch"
                    else:
                        typ = call_types(nb, pool.side_tokens)
                        a = align_calls(typ, e, cfg.align)
                        plain = np.zeros(K, bool) if cfg.stretch_mode != "once" or cfg.align != "type"                             else ~primary_copies(typ, a, e)
                        plan.update(path="matched", reason="ok" if cfg.force is None else cfg.force, entry=e,
                                    typ=typ, a=a, plain=plain)
        plans.append(plan)

    base = namespace << 32
    nxt = base
    hashes = [[None] * len(s.calls) for s in sess]
    for si, s in enumerate(sess):                       # simulated sessions do not interact with the others
        if plans[si]["path"] == "simulated" and s.calls:
            hashes[si], used = _simulated(s, nxt)
            nxt += used

    # visit the calls of matched sessions in root-clock order, session order forced
    ev = []
    for si, s in enumerate(sess):
        if plans[si]["path"] != "matched":
            continue
        t = np.maximum.accumulate(session_clock(s) + (s.start_offset_s if si else 0.0))
        ev += [(float(t[k]), si, k) for k in range(len(s.calls))]
    ev.sort()
    hist = [([], []) for _ in sess]                     # per session: (side call idx, main call idx) visited
    high = [(-1, -1) for _ in sess]                     # per session: (blocks, call idx) of the largest main call so far
    child_main = []                                     # (session, call) of visited main calls of children
    root_b = cfg.shared_prefix_tokens // BLOCK
    child_b = cfg.shared_child_prefix_tokens // BLOCK
    empty = np.empty(0, np.int64)
    for _, si, k in ev:
        p, c = plans[si], sess[si].calls[k]
        e, n, t, j = p["entry"], int(p["nb"][k]), int(p["typ"][k]), int(p["a"][k])
        ref, shared = None, 0
        plain = bool(p["plain"][k]) and bool(hist[si][1])
        if plain:                                        # extra copy of a stretched grow call: continue the chain
            ref = (si, hist[si][1][-1])
        elif cfg.align == "position":
            if j >= 0 and e.ref[j] >= 0 and k > 0:
                ref = (si, max(k - int(e.lag_calls[j]), 0))
        elif j >= 0:
            hm = hist[si][1]
            if e.rclass[j] == 2 or (t == RESUME and e.rclass[j] == 1 and e.lag[j] == 1 and hm and high[si][1] >= 0
                                    and len(hashes[si][hm[-1]]) and len(hashes[si][high[si][1]])
                                    and hashes[si][hm[-1]][0] != hashes[si][high[si][1]][0]):
                # the high-water call; also when the pattern says "previous main call" but that call
                # is here an unrelated one-off prompt (it shares nothing with the main chain)
                if high[si][1] >= 0:
                    ref = (si, high[si][1])
            elif e.rclass[j] >= 0:
                h = hist[si][int(e.rclass[j])]
                if h:
                    ref = (si, h[max(len(h) - int(e.lag[j]), 0)])
        else:
            p["defaults"] += 1
            if t == RESUME:
                ref = (si, high[si][1])
            elif t in (GROW, DIP, DROP, TRIM) and hist[si][1]:
                ref = (si, hist[si][1][-1])
        if ref is not None:
            n_ref = len(hashes[ref[0]][ref[1]])
            if plain:
                shared = n_ref
            elif j < 0:                                  # simulated rule against the previous main call
                shared = n_ref if t in (GROW, RESUME) else max(0, (c.in_tokens - c.new_tokens) // BLOCK)
            else:
                r = int(e.ref[j])
                whole = e.shared[j] == e.n[r] or e.shared[j] == e.n[j]
                shared = n_ref if whole else int(round(e.shared[j] / max(e.n[r], 1) * n_ref))
            shared = int(min(shared, n, n_ref))
        if si > 0 and j >= 0 and t != SIDE and not plain:   # cross-session prefix of a child
            xk = int(e.xkind[j])
            xref, xs = None, 0
            sib = next(((s2, k2) for s2, k2 in reversed(child_main) if s2 != si), None)
            if xk == X_SIBLING and sib is not None:
                xref, xs = sib, int(round(e.xshared[j] / max(e.n[j], 1) * n))
            elif xk == X_PARENT and hist[0][1] and plans[0]["path"] == "matched":
                xref, xs = (0, hist[0][1][-1]), int(e.xshared[j])
            elif xk == X_NONE and t == FIRST and e.firstborn and sib is not None:
                xref, xs = sib, int(round(pool.sib_share * n))   # the pool child had no sibling yet; this one has
            if xref is not None:
                xs = min(xs, n, len(hashes[xref[0]][xref[1]]))
                if xs > shared:
                    ref, shared = xref, xs
        head = hashes[ref[0]][ref[1]][:shared] if shared else empty
        if shared == 0 and t != SIDE:                     # fresh main chain: optional common prefix
            b = min(n, child_b if si else root_b)
            if b:
                head = np.arange(b, dtype=np.int64) + (CHILD_PREFIX_BASE if si else 0)
        fresh = n - len(head)
        hashes[si][k] = np.concatenate([head, np.arange(nxt, nxt + fresh, dtype=np.int64)])
        nxt += fresh
        hist[si][0 if t == SIDE else 1].append(k)
        if t != SIDE and n >= high[si][0]:
            high[si] = (n, k)
        if si > 0 and t != SIDE:
            child_main.append((si, k))
    if nxt - base >= 1 << 32:
        raise OverflowError("more than 2**32 blocks in one root tree")
    for si, s in enumerate(sess):
        for c, h in zip(s.calls, hashes[si]):
            c.hash_ids = h
        p = plans[si]
        s.provenance.update(fill=p["path"], fill_reason=p["reason"], pool_id=p["pool_id"], distance=p["dist"],
                            stretch=p["stretch"], fill_default_calls=int(p["defaults"]), namespace=int(namespace),
                            block_size=BLOCK)
    return sess


def fill(session: Session, pool: Pool | None, rng: np.random.Generator, namespace: int = 1,
         cfg: FillConfig | None = None, **overrides) -> Session:
    """Write ``hash_ids`` on every call of one session (a copy is returned). List lengths are
    ceil(in_tokens / 64). For a root with subagent sessions use ``fill_tree`` / ``fill_sessions``:
    a child filled alone cannot share a prefix with its parent or siblings."""
    return fill_tree(session, [], pool, rng, namespace, cfg, **overrides)[0]


def fill_sessions(sessions, pool: Pool | None, rng: np.random.Generator, cfg: FillConfig | None = None,
                  namespace_start: int = 1, **overrides) -> list:
    """Fill many sessions: children are grouped with their root (``parent_id``), every root tree
    gets its own id namespace (``namespace_start``, +1, ...). Returns copies in the input order."""
    sessions = list(sessions)
    ids = {s.id for s in sessions}
    kids = {}
    for s in sessions:
        if s.parent_id is not None and s.parent_id in ids:
            kids.setdefault(s.parent_id, []).append(s)
    out, ns = {}, namespace_start
    for s in sessions:
        if s.parent_id is not None and s.parent_id in ids:
            continue
        ch = sorted(kids.get(s.id, []), key=lambda c: c.start_offset_s)
        for f in fill_tree(s, ch, pool, rng, ns, cfg, **overrides):
            out[f.id] = f
        ns += 1
    return [out[s.id] for s in sessions]


def provenance_table(sessions) -> pd.DataFrame:
    """One row per filled session: path, reason, pool id, distance, stretch."""
    return pd.DataFrame([{"session_id": s.id, "is_child": s.parent_id is not None, "calls": len(s.calls),
                          **{k: s.provenance.get(k) for k in ("fill", "fill_reason", "pool_id", "distance",
                                                              "stretch", "fill_default_calls", "namespace")}}
                         for s in sessions])
