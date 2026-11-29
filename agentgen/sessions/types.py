"""Session / Call types and conversion to and from the unified per-request schema.

See CONTRACT_sessions.md. A ``Session`` carries relative timing only (closed-loop gaps and
service times); absolute start times belong to the arrival/scheduling half.

Performance / columnar path
---------------------------
``from_unified`` on the full TraceLab frame (665K calls, 8K sessions) builds 665K ``Call``
objects in a few seconds, and ``to_unified`` takes about as long. That is fine for generation
and writing, but every metric in ``phi`` runs on the unified DataFrame (the columnar path),
never on the object list: ``phi`` functions accept either form and convert a ``list[Session]``
once with ``to_unified``. Generators that already hold columns should return a DataFrame.

What the round trip keeps and drops (``to_unified(from_unified(df))``)
---------------------------------------------------------------------
kept exactly : session_id, parent_session_id, req_idx, in_tokens, out_tokens, new_tokens (when
               non-null in df), gap_before_s, latency_s, hash_ids/block_size, client_id and source
               (carried in ``Session.provenance``), t_rel (rebuilt as the closed-loop sum of
               latency and gap; equal to the recorded value when gap = start - previous end and
               the latency is known: exact on Weka; on TraceLab 45 calls have a null latency,
               so t_rel drifts after them, 10.9K of 665K rows), t_root_rel (= start_offset_s +
               t_rel).
changed      : t_abs -> null (contract). turn_idx -> number of ``user`` calls so far minus 1
               (null for a session without any ``user`` call, i.e. no turn information). kind
               ``compaction`` -> ``Call.compaction=True`` with kind ``user`` if it opened a turn,
               else ``tool_result``. tool_names -> ``[tool_category]`` (the call's dominant
               category; ``phi.tool_category`` maps a category name to itself, so tool shares are
               unchanged). new_tokens, where df has null, is filled with the logical growth
               (in - previous in when the prompt grew, else the whole prompt).
dropped      : cached_tokens_reported, tool_latency_s, is_error, ttft_s, model (replaced by the
               provider name when ``features['provider']`` is known).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import schema
from . import phi as _phi

BLOCK_SIZE = 64
CALL_KINDS = ("user", "tool_result", "subagent", "unknown")


@dataclass
class Call:
    idx: int
    kind: str                 # "user" | "tool_result" | "subagent" | "unknown"
    gap_before_s: float       # end of previous call in this session -> start of this one (closed-loop); 0 for the first
    latency_s: float | None   # recorded/sampled service time; a replay harness may ignore it
    in_tokens: int            # full prompt length
    new_tokens: int           # tokens appended since the previous call of this session
    out_tokens: int
    hash_ids: list[int] | None  # 64-token blocks, numbered per ROOT session: a root and its subagent children
    #                             share one id namespace (fill: namespace << 32), so equal ids inside a root tree
    #                             mean shared content; ids never collide across roots unless shared on request.
    #                             Any int sequence (numpy arrays are kept as they are).
    tool_category: str | None  # dominant category of the tools invoked by this call's response
    spawns: list[str] = field(default_factory=list)  # ids of child sessions started by this call's response
    compaction: bool = False  # this call follows a compaction


@dataclass
class Session:
    id: str
    parent_id: str | None
    start_offset_s: float     # relative to the root session start; 0 for roots
    features: dict[str, float]  # x_s, as computed by phi.session_features
    calls: list[Call]
    provenance: dict = field(default_factory=dict)


def _isnull(v) -> bool:
    return v is None or v is pd.NA or (isinstance(v, float) and v != v)


def from_unified(df: pd.DataFrame, features: bool = True) -> list[Session]:
    """Unified per-request frame -> sessions (ordered by session_id, calls by req_idx).

    ``features=True`` fills ``Session.features`` with ``phi.session_features`` (NaN where the
    source cannot provide a feature). Child sessions get ``parent_id`` and ``start_offset_s``
    (first ``t_root_rel``; 0 when the frame has no ``t_root_rel``), and each child is listed in
    ``spawns`` of the last parent call that started at or before the child's start.
    """
    d = df.sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True)
    n = len(d)
    if n == 0:
        return []
    sid = d["session_id"].astype(object).to_numpy()
    first = np.ones(n, bool)
    first[1:] = sid[1:] != sid[:-1]
    starts = np.flatnonzero(first)
    ends = np.append(starts[1:], n)

    def col(name, default=np.nan):
        return pd.to_numeric(d[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan) \
            if name in d else np.full(n, default)

    inn = col("in_tokens")
    out = col("out_tokens")
    prev_in = np.where(first, 0.0, np.roll(inn, 1))
    new = col("new_tokens")
    new = np.where(np.isnan(new), np.where(inn >= prev_in, inn - prev_in, inn), new)
    gap = np.where(first, 0.0, np.nan_to_num(col("gap_before_s"), nan=0.0))
    lat = col("latency_s")
    kind = d["kind"].astype(object).to_numpy().copy()
    comp = _phi.compaction_flags(inn, first, kind)
    tidx = col("turn_idx")
    turn_start = first | (np.nan_to_num(tidx, nan=-1) != np.roll(np.nan_to_num(tidx, nan=-1), 1))
    is_c = kind == "compaction"
    kind[is_c & turn_start] = "user"
    kind[is_c & ~turn_start] = "tool_result"
    cats = _phi.call_tool_category(d["tool_names"]) if "tool_names" in d else np.full(n, None, object)
    hv = d["hash_ids"].to_numpy() if "hash_ids" in d else None
    bsz = col("block_size")
    t_rel = col("t_rel", 0.0)
    has_root = "t_root_rel" in d and d["t_root_rel"].notna().any()
    t_root = col("t_root_rel") if has_root else None
    parent = d["parent_session_id"].astype(object).to_numpy() if "parent_session_id" in d \
        else np.full(n, None, object)
    client = d["client_id"].astype(object).to_numpy() if "client_id" in d else np.full(n, None, object)
    source = d["source"].astype(object).to_numpy() if "source" in d else np.full(n, None, object)

    feats = {}
    if features:
        f = _phi.session_features(df)
        feats = dict(zip(f["session_id"], f[_phi.FEATURES].to_dict("records")))

    inn_i, new_i, out_i = inn.astype(np.int64), new.astype(np.int64), out.astype(np.int64)
    sessions, by_id = [], {}
    for a, b in zip(starts, ends):
        calls = []
        for i in range(a, b):
            h = None
            if hv is not None:
                h = hv[i]
                if _isnull(h):
                    h = None
            calls.append(Call(idx=i - a, kind=kind[i], gap_before_s=float(gap[i]),
                              latency_s=None if lat[i] != lat[i] else float(lat[i]),
                              in_tokens=int(inn_i[i]), new_tokens=int(new_i[i]), out_tokens=int(out_i[i]),
                              hash_ids=h, tool_category=cats[i], spawns=[], compaction=bool(comp[i])))
        p = None if _isnull(parent[a]) else parent[a]
        prov = {"row": sid[a]}
        if not _isnull(client[a]):
            prov["client_id"] = client[a]
        if not _isnull(source[a]):
            prov["source"] = source[a]
        if hv is not None and bsz[a] == bsz[a]:
            prov["block_size"] = int(bsz[a])
        off = float(t_root[a]) if (t_root is not None and p is not None and t_root[a] == t_root[a]) else 0.0
        s = Session(id=sid[a], parent_id=p, start_offset_s=off, features=feats.get(sid[a], {}),
                    calls=calls, provenance=prov)
        s._t = (t_root if t_root is not None else t_rel)[a:b]  # transient: call starts for spawn linking
        sessions.append(s)
        by_id[s.id] = s
    for s in sessions:
        par = by_id.get(s.parent_id) if s.parent_id is not None else None
        if par is not None:
            k = int(np.searchsorted(par._t, s.start_offset_s, side="right")) - 1
            par.calls[max(k, 0)].spawns.append(s.id)
    for s in sessions:
        del s._t
    return sessions


def to_unified(sessions: list[Session], source: str | None = None, block_size: int = BLOCK_SIZE,
               validate: bool = True) -> pd.DataFrame:
    """Sessions -> unified per-request frame (passes ``agentgen.schema.validate``).

    ``t_abs`` is null; ``t_rel`` is the closed-loop clock: start_k = start_{k-1} + latency_{k-1}
    (0 if unknown) + gap_k. Extension columns: ``latency_s``; ``t_root_rel`` = start_offset_s +
    t_rel; ``model`` = provider name when ``features['provider']`` is known. ``source`` defaults to
    ``provenance['source']`` or "gen:sessions"; ``block_size`` to ``provenance['block_size']``.
    """
    C = {c: [] for c in ("source", "client_id", "session_id", "parent_session_id", "req_idx", "turn_idx",
                         "kind", "t_rel", "in_tokens", "new_tokens", "out_tokens", "hash_ids",
                         "block_size", "gap_before_s", "tool_names", "latency_s", "t_root_rel", "model")}
    for s in sessions:
        m = len(s.calls)
        if m == 0:
            continue
        src = source or s.provenance.get("source") or "gen:sessions"
        bs = s.provenance.get("block_size", block_size)
        prov = s.features.get("provider", np.nan) if s.features else np.nan
        model = _phi.PROVIDER_NAMES.get(int(prov)) if prov == prov else None
        has_turns = any(c.kind == "user" for c in s.calls)
        t, turn, lat_prev = 0.0, -1, 0.0
        for j, c in enumerate(s.calls):
            if j:
                t += lat_prev + c.gap_before_s
            if c.kind == "user":
                turn += 1
            lat_prev = c.latency_s if c.latency_s is not None and c.latency_s > 0 else 0.0
            C["req_idx"].append(j)
            C["turn_idx"].append(max(turn, 0) if has_turns else None)
            C["kind"].append(c.kind)
            C["t_rel"].append(max(t, 0.0))
            C["in_tokens"].append(c.in_tokens)
            C["new_tokens"].append(c.new_tokens)
            C["out_tokens"].append(c.out_tokens)
            C["hash_ids"].append(None if c.hash_ids is None else np.asarray(c.hash_ids, dtype=np.int64))
            C["block_size"].append(None if c.hash_ids is None else bs)
            C["gap_before_s"].append(None if j == 0 else c.gap_before_s)
            C["tool_names"].append(None if c.tool_category is None else [c.tool_category])
            C["latency_s"].append(c.latency_s)
            C["t_root_rel"].append(s.start_offset_s + max(t, 0.0))
        C["source"] += [src] * m
        C["client_id"] += [s.provenance.get("client_id")] * m
        C["session_id"] += [s.id] * m
        C["parent_session_id"] += [s.parent_id] * m
        C["model"] += [model] * m
    n = len(C["req_idx"])
    C["t_abs"] = [None] * n
    for c in ("cached_tokens_reported", "tool_latency_s", "is_error"):
        C[c] = [None] * n
    df = pd.DataFrame({c: pd.Series(C[c], dtype=object) for c in schema.COLUMNS + ["latency_s", "t_root_rel", "model"]})
    df = schema.coerce(df)
    if validate:
        schema.validate(df)
    return df
