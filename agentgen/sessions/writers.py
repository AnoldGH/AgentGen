"""Writers (W7): sessions -> files a replay harness can read, plus a reader for round trips.

    write_weka(sessions, path)       AIPerf "Weka trace" format: closed-loop delays, subagents SPAWN/JOIN
    write_mooncake(sessions, path)   AIPerf "mooncake_trace" JSONL: open-loop timestamps
    write_unified(sessions, path)    unified per-request parquet (``types.to_unified``)
    read_weka(path) -> list[Session] the inverse of ``write_weka`` (same derivation as ``ingest/weka.py``)

Findings, the AIPerf source lines each statement below rests on, the round-trip numbers and the
worked replay example are in ``experiments/sessions/WRITER_NOTES.md``.

Weka trace format, as AIPerf 0.14.0 reads it (``aiperf/dataset/loader/weka_trace_models.py``; every
model is ``extra="forbid"``, so a key not listed here makes the file invalid):

    trace    {id, models, block_size, hash_id_scope="local", requests[]}       (+ optional tool_tokens,
                                                                                 system_tokens, totals)
    request  {t, type in {"s","n"}, model, in, out}  required
             {hash_ids, api_time, think_time, input_types, output_types, stop} optional; ttft only on "s"
    subagent {t, type="subagent", agent_id, subagent_type, status, requests[], models}  required
             {duration_ms, total_tokens, tool_use_count, tool_tokens, system_tokens}    optional

How each field is derived from ``Session`` / ``Call`` (``write_weka``)
---------------------------------------------------------------------
clock          Every session gets its closed-loop clock, the rule of ``types.to_unified``:
               start_0 = 0, start_k = start_{k-1} + latency_{k-1} + gap_before_s_k, where an unknown
               latency counts as 0 (or ``default_latency_s``). A child's clock is shifted by its
               ``start_offset_s`` (seconds since the root start).
id             root ``Session.id``.
t              clock value in seconds since the root start, rounded to ``t_decimals`` (6); requests
               of a session are written in call order and ``t`` is non-decreasing (a gap below
               ``-latency`` would make it decrease: clamped and counted in ``stats['t_clamped']``).
               AIPerf computes the delay before call k as max(0, t_k - t_{k-1} - api_time_{k-1}),
               which is ``gap_before_s`` again, clipped at 0.
api_time       ``Call.latency_s``; if None, ``default_latency_s`` when given, else the key is omitted
               (AIPerf: ``None``, treated as a zero-length interval).
think_time     max(0, gap_before_s); 0 for a child's first call; omitted for the root's first call.
               Only read by AIPerf under ``--use-think-time-only``, where it then equals our gap.
in, out        ``in_tokens``, ``out_tokens`` (AIPerf sends max(out, 1) as ``max_tokens``).
hash_ids       ``Call.hash_ids``. Our ids are numbered per root as (namespace << 32) | local; when all
               ids of a root tree share one namespace the local part is written (the inverse of the
               ingest), otherwise the ids are written as they are. ``hash_id_scope`` is "local" (the
               only value AIPerf accepts), so ids shared ACROSS roots lose that meaning in the file.
               A call without hash ids: ``missing_hash_ids="error"`` (default) raises;
               ``"simulate"`` writes a logical chain (``simulated_chain``: an appended-to prompt
               keeps the previous ids and adds fresh ones up to ceil(in/block); a rewritten prompt
               keeps floor((in - new)/block)); ``"empty"`` writes [] (AIPerf
               then sends unrelated filler for every call: no prefix reuse at all).
block_size     ``provenance['block_size']`` of the root, else 64.
model          not in our types. ``model`` argument: a name, or ``f(session, call) -> name``; default
               ``provenance['models'][call.idx]``, then ``provenance['model']``, then "agentgen-main".
               ``subagent_model`` overrides the name for child sessions. AIPerf maps the names onto
               its ``--model`` list per trace and never continues a hash chain across models.
type           "s" for root calls, "n" for subagent calls (the corpus convention; AIPerf replays
               both alike). ``ttft`` is not in our types and is not written.
input_types    only for sessions that know their triggers (some call of kind user / tool_result):
stop           ["tool_result"] or ["text"]; ``stop`` = "tool_use" when the next call is a
               tool_result, "end_turn" when it is a user call or there is none.
models         sorted distinct model names (trace: whole tree; subagent: its own requests).
subagent entry one per child session with at least one call:
  agent_id       child id without the "<root id>/" prefix (the ingest's naming), else the whole id.
  position       directly after the request of the call that lists the child in ``Call.spawns``
                 (AIPerf spawns from the last parent request BEFORE the entry in list order). A
                 child nobody lists is anchored on the last root call that started at or before it.
  t              ``marker_t="spawn"`` (default): min(child start, end of the spawning call);
                 ``marker_t="first_request"``: the child's first request (what the corpus does).
                 AIPerf starts a child (child start - marker t) after the spawning call returns, or
                 (child start - parent start) after it is ISSUED when the marker lies inside the
                 parent's [t, t + api_time). With the corpus convention the first offset is 0, i.e.
                 the delay between the parent's response and the child's first request is dropped.
  duration_ms    round((last request end - marker t) * 1000); AIPerf joins the child on the first
                 later parent request with t >= marker t + duration.
  total_tokens   sum of in + out over the child's requests.
  subagent_type  "Subagent"; status "completed"; tool_use_count null (all as in the corpus).
Not expressible: nested subagents (a grandchild becomes a subagent of the root, anchored by time),
ids shared across roots, ``Call.kind`` beyond tool_result/other, ``tool_category``, ``compaction``,
``new_tokens``, ``features``, ``provenance``. ``read_weka`` re-derives kind, compaction and
new_tokens the way ``types.from_unified`` does for the ingested corpus.
"""
from __future__ import annotations

import json
import math
import os
import re
import warnings
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence

import numpy as np

from . import phi as _phi
from .types import BLOCK_SIZE, Call, Session, to_unified

DEFAULT_MODEL = "agentgen-main"
_LOW32 = (1 << 32) - 1
_REQ_KEYS = {"t", "type", "model", "in", "out", "hash_ids", "input_types", "output_types", "stop",
             "api_time", "think_time", "ttft"}
_SUB_KEYS = {"t", "type", "agent_id", "subagent_type", "duration_ms", "total_tokens", "tool_use_count",
             "status", "requests", "models", "tool_tokens", "system_tokens"}
_TRACE_KEYS = {"id", "models", "block_size", "hash_id_scope", "tool_tokens", "system_tokens", "requests",
               "totals"}


# ------------------------------------------------------------------------------ helpers
def _lat(c: Call, default_latency_s: float | None) -> float | None:
    v = c.latency_s
    if v is None or not math.isfinite(v):
        v = default_latency_s
    return None if v is None else float(v)


def session_starts(s: Session, default_latency_s: float | None = None) -> tuple[np.ndarray, int]:
    """Call starts on the session's own closed-loop clock, and the number of clamped values.

    The rule of ``types.to_unified``; in addition the starts are kept non-decreasing: a call that
    would start before the previous one is moved to the previous start, and later calls follow
    from there (their gaps are kept).
    """
    t = np.zeros(len(s.calls))
    acc, lat_prev, prev, clamped = 0.0, 0.0, 0.0, 0
    for j, c in enumerate(s.calls):
        if j:
            acc += lat_prev + float(c.gap_before_s)
        v = _lat(c, default_latency_s)
        lat_prev = v if v is not None and v > 0 else 0.0
        if acc < prev:                 # gap below -latency: this call would start before the previous one
            clamped += prev - acc > 1e-9   # (float noise on equal starts is not counted)
            acc = prev
        t[j] = prev = acc
    return t, clamped


def _trees(sessions: Sequence[Session]) -> list[tuple[Session, list[Session]]]:
    """[(root, descendants in input order)], roots in input order. Sessions without calls are dropped."""
    by_id: dict[str, Session] = {}
    for s in sessions:
        if s.id in by_id:
            raise ValueError(f"duplicate session id {s.id!r}")
        by_id[s.id] = s
    root_of: dict[str, str] = {}

    def find(s: Session) -> str:
        chain = []
        while s.id not in root_of:
            chain.append(s.id)
            if s.parent_id is None:
                root_of[s.id] = s.id
                break
            if s.parent_id not in by_id:
                raise ValueError(f"session {s.id!r}: parent {s.parent_id!r} is not among the sessions to write")
            if s.parent_id in chain:
                raise ValueError(f"session {s.id!r}: parent cycle")
            s = by_id[s.parent_id]
        r = root_of[s.id]
        for i in chain:
            root_of[i] = r
        return r

    out: dict[str, tuple[Session, list[Session]]] = {s.id: (s, []) for s in sessions if s.parent_id is None}
    for s in sessions:
        if s.parent_id is not None:
            out[find(s)][1].append(s)
    return [(r, [c for c in kids if c.calls]) for r, kids in out.values() if r.calls]


def _model_fn(model, subagent_model) -> Callable[[Session, Call], str]:
    def base(s: Session, c: Call) -> str:
        if callable(model):
            return str(model(s, c))
        if model is not None:
            return str(model)
        per_call = s.provenance.get("models") if s.provenance else None
        if per_call is not None and c.idx < len(per_call) and per_call[c.idx]:
            return str(per_call[c.idx])
        return str((s.provenance or {}).get("model") or DEFAULT_MODEL)

    def f(s: Session, c: Call) -> str:
        if s.parent_id is not None and subagent_model is not None:
            return str(subagent_model(s, c)) if callable(subagent_model) else str(subagent_model)
        return base(s, c)
    return f


def simulated_chain(s: Session, block_size: int, start_id: int) -> tuple[list[np.ndarray], int]:
    """A logical prefix chain for a session without hash ids; returns (ids per call, next free id).

    Call k has ceil(in_k / block) ids. With P = in_k - new_k the tokens kept from call k-1:
    P >= in_{k-1} (the prompt was only appended to) keeps the whole previous chain, including
    its partial last block; P < in_{k-1} (the context was rewritten, e.g. a compaction) keeps
    floor(P / block) blocks. The rest are fresh ids.

    Keeping the partial last block is AIPerf's convention ("a hashed partial last block holds the
    first in % block tokens of it", ``weka_synth_buf.py``): an appended-to prompt then extends the
    previous one token for token and AIPerf sends it as a delta. Dropping that block instead (the
    rule of ``gen.common.iter_prefix_chains``) makes AIPerf rebuild the context on every call.
    """
    out, chain, nxt, prev_in = [], np.empty(0, dtype=np.int64), int(start_id), 0
    for j, c in enumerate(s.calls):
        nb = max(1, math.ceil(c.in_tokens / block_size))
        kept = c.in_tokens - c.new_tokens
        keep = 0 if j == 0 else len(chain) if kept >= prev_in else max(0, kept // block_size)
        keep = min(keep, len(chain), nb)
        chain = np.concatenate([chain[:keep], np.arange(nxt, nxt + nb - keep, dtype=np.int64)])
        nxt += nb - keep
        prev_in = c.in_tokens
        out.append(chain)
    return out, nxt


def _tree_hash_ids(root: Session, kids: list[Session], block_size: int, missing: str, mode: str,
                   stats: dict) -> dict[str, list[list[int]]]:
    """Per session, per call: the id list to write (plain ints, local to the trace)."""
    if missing not in ("error", "simulate", "empty"):
        raise ValueError(f"missing_hash_ids={missing!r}")
    if mode not in ("auto", "keep"):
        raise ValueError(f"hash_ids={mode!r}")
    tree = [root] + kids
    arrs: dict[str, list[np.ndarray | None]] = {}
    high, top = set(), -1
    for s in tree:
        row = []
        for c in s.calls:
            if c.hash_ids is None:
                row.append(None)
                continue
            a = np.asarray(c.hash_ids, dtype=np.int64)
            if a.size:
                if int(a.min()) < 0:
                    raise ValueError(f"session {s.id!r} call {c.idx}: negative hash id")
                high.update(np.unique(a >> 32).tolist())
            row.append(a)
        arrs[s.id] = row
    local = mode == "auto" and len(high) <= 1
    for s in tree:
        for a in arrs[s.id]:
            if a is not None and a.size:
                top = max(top, int((a & _LOW32).max()) if local else int(a.max()))
    nxt = top + 1
    out = {}
    for s in tree:
        row = arrs[s.id]
        if any(a is None for a in row):
            if missing == "error":
                raise ValueError(
                    f"session {s.id!r} has calls without hash_ids. AIPerf builds the prompt from hash_ids, so "
                    "without them no call shares a prefix with an earlier one. Run the prefix fill first, or pass "
                    "missing_hash_ids='simulate' (logical chain from in_tokens/new_tokens) or 'empty'.")
            stats["sessions_without_hash_ids"] += 1
            if missing == "simulate":
                sim, nxt = simulated_chain(s, block_size, nxt)
                out[s.id] = [x.tolist() for x in sim]
            else:
                out[s.id] = [[] for _ in row]
            continue
        out[s.id] = [((a & _LOW32) if local else a).tolist() for a in row]
        for a, c in zip(row, s.calls):
            if not (c.in_tokens // block_size <= len(a) <= math.ceil(c.in_tokens / block_size)):
                stats["hash_len_mismatch"] += 1
    stats["hash_ids_local" if local else "hash_ids_kept"] += 1
    return out


def _requests(s: Session, t: np.ndarray, ids: list[list[int]], model_of, default_latency_s, child: bool,
              nd: int) -> list[dict]:
    known = any(c.kind in ("user", "tool_result") for c in s.calls)
    out = []
    for j, c in enumerate(s.calls):
        q: dict = {"t": float(t[j])}
        if child:
            q["type"] = "n"
        q["model"] = model_of(s, c)
        q["in"] = int(c.in_tokens)
        q["out"] = int(c.out_tokens)
        q["hash_ids"] = ids[j]
        if known:
            if c.kind == "tool_result":
                q["input_types"] = ["tool_result"]
            elif c.kind in ("user", "subagent"):
                q["input_types"] = ["text"]
            nk = s.calls[j + 1].kind if j + 1 < len(s.calls) else "user"
            if nk == "tool_result":
                q["stop"] = "tool_use"
            elif nk == "user":
                q["stop"] = "end_turn"
        v = _lat(c, default_latency_s)
        if v is not None:
            q["api_time"] = v
        if j or child:
            q["think_time"] = round(max(float(c.gap_before_s), 0.0), nd) if j else 0.0
        if not child:
            q["type"] = "s"
        out.append(q)
    return out


def _end(q: dict) -> float:
    return q["t"] + max(q.get("api_time") or 0.0, 0.0)


def weka_records(sessions: Sequence[Session], *, model=None, subagent_model=None,
                 default_latency_s: float | None = None, marker_t: str = "spawn",
                 missing_hash_ids: str = "error", hash_ids: str = "auto", t_decimals: int = 6,
                 stats: dict | None = None) -> Iterator[dict]:
    """One Weka trace object per root session (see the module docstring for every field)."""
    if marker_t not in ("spawn", "first_request"):
        raise ValueError(f"marker_t={marker_t!r}")
    st = stats if stats is not None else {}
    for k in ("roots", "subagents", "requests", "t_clamped", "latency_missing", "sessions_without_hash_ids",
              "hash_len_mismatch", "hash_ids_local", "hash_ids_kept", "nested_flattened", "anchored_by_time",
              "child_before_spawn_call", "child_before_root"):
        st.setdefault(k, 0)
    model_of = _model_fn(model, subagent_model)
    nd = t_decimals
    for root, kids in _trees(sessions):
        bs = int((root.provenance or {}).get("block_size") or BLOCK_SIZE)
        ids = _tree_hash_ids(root, kids, bs, missing_hash_ids, hash_ids, st)
        rt, cl = session_starts(root, default_latency_s)
        st["t_clamped"] += cl
        rt = np.round(rt, nd)
        own = _requests(root, rt, ids[root.id], model_of, default_latency_s, False, nd)
        st["latency_missing"] += sum("api_time" not in q for q in own)
        anchor = {cid: j for j, c in enumerate(root.calls) for cid in c.spawns}
        after: dict[int, list[tuple]] = {}
        seen_agents: set[str] = set()
        for ch in kids:
            ct, cl = session_starts(ch, default_latency_s)
            st["t_clamped"] += cl
            off = float(ch.start_offset_s)
            if off < 0:
                st["child_before_root"] += 1
                off = 0.0
            ct = np.round(off + ct, nd)
            inner = _requests(ch, ct, ids[ch.id], model_of, default_latency_s, True, nd)
            st["latency_missing"] += sum("api_time" not in q for q in inner)
            t0 = inner[0]["t"]
            k = anchor.get(ch.id) if ch.parent_id == root.id else None
            if k is None:
                st["nested_flattened" if ch.parent_id != root.id else "anchored_by_time"] += 1
                k = max(int(np.searchsorted(rt, t0, side="right")) - 1, 0)
            elif t0 < own[k]["t"]:
                st["child_before_spawn_call"] += 1
            mt = t0 if marker_t == "first_request" else min(t0, max(_end(own[k]), own[k]["t"]))
            mt = round(mt, nd)
            aid = ch.id[len(root.id) + 1:] if ch.id.startswith(root.id + "/") else ch.id
            if aid in seen_agents:
                raise ValueError(f"root {root.id!r}: duplicate subagent id {aid!r}")
            seen_agents.add(aid)
            entry = {"t": mt, "type": "subagent", "agent_id": aid, "subagent_type": "Subagent",
                     "duration_ms": int(round((_end(inner[-1]) - mt) * 1000.0)),
                     "total_tokens": int(sum(q["in"] + q["out"] for q in inner)), "tool_use_count": None,
                     "status": "completed", "requests": inner, "models": sorted({q["model"] for q in inner})}
            after.setdefault(k, []).append((mt, t0, aid, entry))
            st["subagents"] += 1
            st["requests"] += len(inner)
        reqs: list[dict] = []
        models = {q["model"] for q in own}
        for j, q in enumerate(own):
            reqs.append(q)
            for _, _, _, entry in sorted(after.get(j, []), key=lambda e: e[:3]):
                reqs.append(entry)
                models.update(entry["models"])
        st["roots"] += 1
        st["requests"] += len(own)
        yield {"id": str(root.id), "models": sorted(models), "block_size": bs, "hash_id_scope": "local",
               "requests": reqs}
    for k in ("t_clamped", "hash_len_mismatch", "child_before_spawn_call", "child_before_root"):
        if st[k]:
            warnings.warn(f"write_weka: {k} = {st[k]} (see agentgen.sessions.writers docstring)", stacklevel=3)


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:120]


def write_weka(sessions: Sequence[Session], path, layout: str = "auto", **kw) -> dict:
    """Write sessions in the Weka trace format; returns counters (``roots``, ``subagents``, ``requests``, ...).

    ``layout``:
      "jsonl"  one file, one root per line: the layout of the published corpus (``traces.jsonl``)
               and of ``agentgen.ingest.weka``.
      "dir"    a directory with one ``NNNNNN_<id>.json`` per root: what AIPerf's file loader takes
               (``--input-file <dir> --custom-dataset-type weka_trace``; it globs ``*.json`` and
               parses one object per file, it does not read JSONL). Files already in the
               directory are left alone: write into an empty one.
      "auto"   "jsonl" when ``path`` ends in ``.jsonl``, a single trace when it ends in ``.json``
               (exactly one root), else "dir".
    Other keywords: see ``weka_records`` and the module docstring.
    """
    path = Path(path)
    if layout == "auto":
        layout = {".jsonl": "jsonl", ".json": "file"}.get(path.suffix.lower(), "dir")
    if layout not in ("jsonl", "dir", "file"):
        raise ValueError(f"layout={layout!r}")
    stats: dict = {}
    recs = weka_records(sessions, stats=stats, **kw)
    dump = lambda r: json.dumps(r, separators=(",", ":"), allow_nan=False)  # noqa: E731
    if layout == "dir":
        path.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(recs):
            with open(path / f"{i:06d}_{_safe_name(r['id'])}.json", "w", encoding="utf-8", newline="\n") as f:
                f.write(dump(r))
    elif layout == "file":
        rs = list(recs)
        if len(rs) != 1:
            raise ValueError(f"a .json file holds exactly one root session, got {len(rs)}; use .jsonl or a directory")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(dump(rs[0]))
    else:
        if path.parent != Path(""):
            os.makedirs(path.parent, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in recs:
                f.write(dump(r) + "\n")
    stats["layout"] = layout
    return stats


# ------------------------------------------------------------------------------ offline format check
def check_weka_record(r: dict, eps: float = 1e-6) -> list[str]:
    """Problems that would make AIPerf 0.14.0 reject or silently change this trace ([] = none).

    Mirrors ``weka_trace_models.py`` (required keys, ``extra="forbid"``, types, ``hash_id_scope``,
    ``block_size > 0``) and the loader's preflight (finite non-negative ``t``; under the absolute
    timestamp basis no nested ``t`` before its marker; unique ``agent_id``; a subagent needs a
    preceding parent request or it is dropped).
    """
    errs: list[str] = []

    def num(x) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

    def req(q, where):
        extra = set(q) - _REQ_KEYS
        if extra:
            errs.append(f"{where}: keys not in the schema {sorted(extra)}")
        for k in ("t", "type", "model", "in", "out"):
            if k not in q:
                errs.append(f"{where}: missing {k}")
        if not num(q.get("t")) or q.get("t", 0) < 0:
            errs.append(f"{where}: t must be finite and >= 0")
        if q.get("type") not in ("s", "n"):
            errs.append(f"{where}: type {q.get('type')!r}")
        if "ttft" in q and q.get("type") != "s":
            errs.append(f"{where}: ttft on a non-streaming request")
        if not isinstance(q.get("model"), str):
            errs.append(f"{where}: model must be a string")
        for k in ("in", "out"):
            if not isinstance(q.get(k), int) or isinstance(q.get(k), bool):
                errs.append(f"{where}: {k} must be an int")
        h = q.get("hash_ids", [])
        if not isinstance(h, list) or any(not isinstance(x, int) or isinstance(x, bool) for x in h):
            errs.append(f"{where}: hash_ids must be a list of ints")
        for k in ("api_time", "think_time", "ttft"):
            if q.get(k) is not None and not num(q[k]):
                errs.append(f"{where}: {k} must be a finite number or null")

    extra = set(r) - _TRACE_KEYS
    if extra:
        errs.append(f"trace: keys not in the schema {sorted(extra)}")
    for k in ("id", "models", "block_size", "hash_id_scope", "requests"):
        if k not in r:
            errs.append(f"trace: missing {k}")
    if errs:
        return errs
    if not isinstance(r["id"], str):
        errs.append("trace: id must be a string")
    if r["hash_id_scope"] != "local":
        errs.append("trace: hash_id_scope must be 'local'")
    if not isinstance(r["block_size"], int) or r["block_size"] <= 0:
        errs.append("trace: block_size must be a positive int")
    agents, seen_parent = set(), False
    for i, q in enumerate(r["requests"]):
        if q.get("type") != "subagent":
            req(q, f"request[{i}]")
            seen_parent = True
            continue
        w = f"subagent[{i}]"
        extra = set(q) - _SUB_KEYS
        if extra:
            errs.append(f"{w}: keys not in the schema {sorted(extra)}")
        for k in ("t", "agent_id", "subagent_type", "status", "requests", "models"):
            if k not in q:
                errs.append(f"{w}: missing {k}")
        if not num(q.get("t")) or q.get("t", 0) < 0:
            errs.append(f"{w}: t must be finite and >= 0")
            continue
        if q.get("agent_id") in agents:
            errs.append(f"{w}: duplicate agent_id {q.get('agent_id')!r}")
        agents.add(q.get("agent_id"))
        if not seen_parent:
            errs.append(f"{w}: no parent request before it (AIPerf drops the subagent)")
        for k in ("duration_ms", "total_tokens", "tool_use_count"):
            if q.get(k) is not None and (not isinstance(q[k], int) or isinstance(q[k], bool)):
                errs.append(f"{w}: {k} must be an int or null")
        for j, x in enumerate(q.get("requests", [])):
            req(x, f"{w}.request[{j}]")
            if num(x.get("t")) and x["t"] < q["t"] - eps:
                errs.append(f"{w}.request[{j}]: t {x['t']} before its marker {q['t']} (read as a RELATIVE corpus)")
    return errs


# ------------------------------------------------------------------------------ reader
def _iter_weka(path) -> Iterator[dict]:
    path = Path(path)
    if path.is_dir():
        for p in sorted(path.glob("*.json")):
            yield json.loads(p.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".json":
        yield json.loads(path.read_text(encoding="utf-8"))
    else:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    yield json.loads(ln)


def read_weka(path, namespace: bool = True, features: bool = False, source: str | None = "weka_file") -> list[Session]:
    """Weka trace file(s) -> sessions, with the derivation of ``agentgen.ingest.weka`` + ``types.from_unified``.

    ``path``: a JSONL file, one ``.json`` trace, or a directory of ``*.json`` (sorted by name).
    Per trace: the root session (id = trace id) and one child per subagent entry (id
    ``<root>/<agent_id>`` as in the ingest, or ``agent_id`` itself when it already starts with the
    root id, which is how ``write_weka`` stores a child id that is not of the form ``<root>/x``;
    ``parent_id`` = root, ``start_offset_s`` = ``t`` of its first request).
    Requests of a session are stable-sorted by ``t``. ``gap_before_s`` = t_k - (t_{k-1} +
    api_time_{k-1}) (a missing ``api_time`` counts as 0 and gives ``latency_s`` None);
    ``new_tokens`` = prompt growth (the whole prompt when it shrank); ``kind`` = "subagent" for a
    child's first call, else from ``input_types`` (tool_result / user), else "unknown";
    ``compaction`` from ``phi.compaction_flags``; ``hash_ids`` = (trace index << 32) | id when
    ``namespace`` (int64 arrays), else as written. ``Call.spawns`` of the last own request before
    the subagent entry in list order (the request AIPerf spawns it from; the first request if
    there is none) lists the child. ``features=True`` fills ``Session.features`` with
    ``phi.session_features``. Sessions come out root first, then its children in file order.
    """
    out: list[Session] = []
    for ns, r in enumerate(_iter_weka(path)):
        bs = int(r.get("block_size") or BLOCK_SIZE)
        rid = str(r["id"])
        pos, own, subs = None, [], []
        for q in r["requests"]:
            if q.get("type") == "subagent":
                subs.append((pos, q))
            else:
                pos = len(own)
                own.append(q)

        def build(sid, parent, reqs) -> tuple[Session, list[int]]:
            order = sorted(range(len(reqs)), key=lambda i: reqs[i]["t"])
            rs = [reqs[i] for i in order]
            inn = np.array([q["in"] for q in rs], dtype=float)
            first = np.zeros(len(rs), bool)
            first[:1] = True
            kinds = []
            for i, q in enumerate(rs):
                it = q.get("input_types")
                kinds.append("subagent" if (parent is not None and i == 0) else
                             ("tool_result" if "tool_result" in it else "user") if it else "unknown")
            comp = _phi.compaction_flags(inn, first, np.array(kinds, dtype=object))
            calls = []
            for i, q in enumerate(rs):
                p = rs[i - 1] if i else None
                h = np.asarray(q.get("hash_ids") or [], dtype=np.int64)
                if namespace:
                    h = (np.int64(ns) << np.int64(32)) | h
                api = q.get("api_time")
                calls.append(Call(
                    idx=i, kind=kinds[i],
                    gap_before_s=float(q["t"] - (p["t"] + (p.get("api_time") or 0.0))) if p else 0.0,
                    latency_s=None if api is None else float(api), in_tokens=int(q["in"]),
                    new_tokens=int(q["in"] - p["in"]) if (p and q["in"] >= p["in"]) else int(q["in"]),
                    out_tokens=int(q["out"]), hash_ids=h, tool_category=None, spawns=[],
                    compaction=bool(comp[i])))
            prov = {"row": sid, "block_size": bs}
            if source:
                prov["source"] = source
            s = Session(id=sid, parent_id=parent, start_offset_s=float(rs[0]["t"]) if (parent and rs) else 0.0,
                        features={}, calls=calls, provenance=prov)
            rank = [0] * len(reqs)
            for new, old in enumerate(order):
                rank[old] = new
            return s, rank

        root, rank = build(rid, None, own)
        out.append(root)
        for p, q in subs:
            inner = q.get("requests") or []
            if not inner:
                continue
            aid = str(q["agent_id"])
            ch, _ = build(aid if aid.startswith(rid) else f"{rid}/{aid}", rid, inner)
            out.append(ch)
            if root.calls:
                root.calls[rank[p] if p is not None else 0].spawns.append(ch.id)
    if features and out:
        f = _phi.session_features(to_unified(out, validate=False))
        by = dict(zip(f["session_id"], f[_phi.FEATURES].to_dict("records")))
        for s in out:
            s.features = by.get(s.id, {})
    return out


# ------------------------------------------------------------------------------ mooncake, unified
def write_mooncake(sessions: Sequence[Session], path, start_times=None, *,
                   default_latency_s: float | None = None, missing_hash_ids: str = "error",
                   block_size: int | None = None) -> int:
    """AIPerf ``mooncake_trace`` JSONL (open loop): one row per call, sorted by time; returns the row count.

    Row: ``timestamp`` (int ms), ``input_length``, ``output_length``, ``hash_ids``, ``session_id``.

    Absolute time. Sessions carry relative timing only, so the root start times are an input:
    ``start_times`` is a sequence with one value per ROOT session (seconds, in the order the roots
    appear in ``sessions``) or a mapping root id -> seconds. **Default (None): every root starts at
    0**, i.e. the roots are overlaid; that is a placeholder, not an arrival process, and a file
    meant for load testing must be given start times by the arrival half. A call's time is
    root start + ``start_offset_s`` of its session + the session's closed-loop clock (start_k =
    start_{k-1} + latency_{k-1} + gap_k, unknown latency = 0 or ``default_latency_s``), so the
    recorded service times are baked into the timestamps: a replay sends call k at that instant
    whether or not call k-1 has returned. Parent/child links are not expressible: a child session
    is just another ``session_id``.

    ``hash_ids`` are written as held (ids are global in this format, and ours never collide across
    roots unless shared on request). The block size is not part of a row: pass ``--isl-block-size``
    = our block size (64) to AIPerf, whose default for this format is 512. A session without hash
    ids: ``missing_hash_ids="error"`` (default) raises, ``"simulate"`` writes a logical chain
    (ids (root index << 32) | n), ``"omit"`` leaves the key out (AIPerf then generates a prompt of
    ``input_length`` tokens with no shared prefix).
    """
    if missing_hash_ids not in ("error", "simulate", "omit"):
        raise ValueError(f"missing_hash_ids={missing_hash_ids!r}")
    trees = _trees(sessions)
    if start_times is None:
        starts = [0.0] * len(trees)
    elif isinstance(start_times, Mapping):
        starts = [float(start_times[r.id]) for r, _ in trees]
    else:
        starts = [float(x) for x in np.asarray(start_times, dtype=float).ravel()]
        if len(starts) != len(trees):
            raise ValueError(f"start_times has {len(starts)} values for {len(trees)} root sessions with calls")
    if any((not math.isfinite(x)) or x < 0 for x in starts):
        raise ValueError("start_times must be finite and >= 0")
    rows = []
    for ri, ((root, kids), t0) in enumerate(zip(trees, starts)):
        bs = int(block_size or (root.provenance or {}).get("block_size") or BLOCK_SIZE)
        nxt = ri << 32
        for s in [root] + kids:
            t, _ = session_starts(s, default_latency_s)
            off = t0 + (float(s.start_offset_s) if s.parent_id is not None else 0.0)
            ids: list | None
            if all(c.hash_ids is not None for c in s.calls):
                ids = [np.asarray(c.hash_ids, dtype=np.int64).tolist() for c in s.calls]
            elif missing_hash_ids == "error":
                raise ValueError(f"session {s.id!r} has calls without hash_ids; run the prefix fill first or pass "
                                 "missing_hash_ids='simulate' or 'omit'")
            elif missing_hash_ids == "simulate":
                sim, nxt = simulated_chain(s, bs, nxt)
                ids = [x.tolist() for x in sim]
            else:
                ids = None
            for j, c in enumerate(s.calls):
                row = {"timestamp": int(round(max(off + float(t[j]), 0.0) * 1000.0)),
                       "input_length": int(c.in_tokens), "output_length": int(c.out_tokens)}
                if ids is not None:
                    row["hash_ids"] = ids[j]
                row["session_id"] = str(s.id)
                rows.append(row)
    rows.sort(key=lambda r: r["timestamp"])
    path = Path(path)
    if path.parent != Path(""):
        os.makedirs(path.parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    return len(rows)


def write_unified(sessions: Sequence[Session], path, **kw) -> int:
    """Unified per-request parquet via ``types.to_unified`` (``t_abs`` null, ``t_rel`` filled); returns the row count."""
    df = to_unified(list(sessions), **kw)
    path = Path(path)
    if path.parent != Path(""):
        os.makedirs(path.parent, exist_ok=True)
    df.to_parquet(path, index=False)
    return len(df)
