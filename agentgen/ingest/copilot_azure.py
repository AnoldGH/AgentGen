"""Azure "GitHub Copilot Coding Agent Traces 2026" (AzurePublicDataset, release ghcp-coding-agent-2026).

Raw: `data/raw/copilot_azure/date.2026-06-0{1..7}.tar.gz`, each holding `date=<day>/shard-NNNN.jsonl.gz`
(one JSON session per line: session_id, date, turns[] with llm_calls[] and tool_batches[]). The archives
are read as a tar STREAM (members are only decompressed and json-parsed; nothing is extracted or
executed). 301,026 sessions, 9.31M LLM calls; no user / client identifiers; models anonymized.

Verified on real rows (not only from the docs; see the "Schema facts" list below):
- Every `timestamp` (LLM call AND tool batch) is the END (completion/log) time, UTC ('...Z', ns string,
  usually ms-precise). Evidence: with start = timestamp - duration_ms, consecutive calls in a turn are
  back-to-back (gap p1/p50/p99 = 0.04 / 0.7 / 127 s, 0.03% negative) and 99% of tool batches fall
  cleanly between the call that requested them and the next call. Reading the timestamp as the START
  (the paper's reading) instead makes 34% of consecutive calls overlap and puts 90% of tool batches
  inside an LLM call. The first call of a turn often has a whole-second timestamp (sub-second part
  truncated to .000000000), so its start is only accurate to ~1 s.
- `duration_ms` (call) is end-to-end client-observed call latency; batch `duration_ms` is the batch's
  wall time; function_calls[].duration_ms is per tool.
- `message_id` / batch `request_id` identify the user REQUEST (shared by all calls of a turn), not the
  individual call, so they cannot link a batch to the call that issued it; we attribute by time.
- tokens: prompt / cached / completion are either all present or all null (null for ~2.5% of calls:
  failed / cancelled calls and some 'Success' calls). cached <= prompt. total = prompt + completion.
- `initiator_type`: 'user' (turn-initiating call), 'agent' (follow-up), or '' (rare).
- No subagent, parallel-branch, or compaction marker exists (message_metadata segment types are System,
  Context, UserMessage, IdeState, History, FunctionCalls, *Instructions; counts in the ingest log).

Column derivation (one row per LLM call that has token counts):
- source            "copilot_azure" (both outputs)
- client_id         null (the release has no user/account/machine id).
- session_id        `session_id` (salted hash; unique across the 7 day partitions, checked at load).
- parent_session_id null (no subagent linkage in the data).
- req_idx           0-based rank of the call's START time inside the session (ties: end time, then
                    original order), over the kept rows.
- turn_idx          rank of the turn inside the session ordered by its earliest call start (ties: array
                    order). Turns with no LLM call get no index.
- kind              "user" if initiator_type == 'user'; else "tool_result" if the call immediately
                    preceding it in the same turn (time order, counting dropped calls) has at least one
                    tool batch attributed to it (see tool_names); else "unknown" (agent continuation with
                    no tool batch in between, turns whose first call is agent-initiated, '' initiator).
                    Never "subagent"/"compaction": the data does not mark them.
- t_abs             call START, epoch seconds UTC = timestamp - duration_ms/1000 (= timestamp if the
                    duration is null).
- t_rel             t_abs - min(t_abs) over the session's kept rows.
- in_tokens         tokens.prompt.
- new_tokens        tokens.prompt - tokens.cached, i.e. tokens beyond the provider-reported cached
                    prefix (same definition as TraceLab's in - reported prefix). Null if cached > prompt.
- cached_tokens_reported  tokens.cached (provider-reported cache-read tokens).
- out_tokens        tokens.completion (paper: excludes reasoning tokens).
- hash_ids, block_size  null (no content identity).
- gap_before_s      t_abs - end of the previous KEPT row in the session (end = timestamp). Null for the
                    first row. Spans turn boundaries (user think time included). Negative = overlap.
- tool_names        names of function_calls in every tool batch of the same turn whose START
                    (timestamp - duration_ms) is >= this call's start and < the next call's start in the
                    turn (time-ordered, counting dropped calls), i.e. the tools run in response to this
                    call. Batches starting before the turn's first call (~0.4%) are not attributed.
                    Empty list when none. Custom tool names are anonymized by the publisher.
- tool_latency_s    wall span of those batches: max(batch end) - min(batch start), seconds; null if none.
- is_error          True if any of those function_calls has status 2 (failure/timeout); False if none has
                    status 2 and at least one has status 1 (success); null otherwise (no tools, or only
                    the undocumented status 0 / null).
- model             `model` ('Model A', ...).
- latency_s         duration_ms / 1000.

Dropped rows: calls whose tokens are null (in_tokens is non-nullable in the schema). They still count
for kind / tool attribution of their neighbours, but not for req_idx, t_rel or gap_before_s.

Outputs: `copilot_azure` (all sessions) and `copilot_azure_sample` (sessions whose
blake2b(session_id) mod 10 == 0, ~10%). `python -m agentgen.ingest copilot_azure sample` writes only the
sample (the full parse is still needed; the sample is a filter of it).
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import os
import sys
import tarfile
from bisect import bisect_right
from calendar import timegm
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .common import finalize, raw_dir

SOURCE = "copilot_azure"
DAYS = [f"2026-06-0{d}" for d in range(1, 8)]

try:
    import orjson as _json
    _loads = _json.loads
except ImportError:  # pragma: no cover
    import json as _json
    _loads = _json.loads

_MIN = {}


def _ts(s: str) -> float:
    """'2026-06-01T14:26:10.123456789Z' -> epoch seconds (UTC)."""
    k = s[:16]
    b = _MIN.get(k)
    if b is None:
        b = _MIN[k] = timegm((int(k[0:4]), int(k[5:7]), int(k[8:10]), int(k[11:13]), int(k[14:16]), 0))
    return b + float(s[17:-1])


def _session(s, out, st):
    sid = s["session_id"]
    turns = []
    for ai, tu in enumerate(s.get("turns") or []):
        calls = []
        for c in tu.get("llm_calls") or []:
            end = _ts(c["timestamp"])
            d = c.get("duration_ms")
            start = end - d / 1000.0 if d is not None else end
            calls.append([start, end, len(calls), c, None])
            for mm in c.get("message_metadata") or ():
                st["seg"][mm.get("type")] += 1
        if not calls:
            st["turns_no_calls"] += 1
            continue
        calls.sort(key=lambda x: (x[0], x[1], x[2]))
        starts = [x[0] for x in calls]
        for b in tu.get("tool_batches") or []:
            be = _ts(b["timestamp"])
            bd = b.get("duration_ms")
            bs = be - bd / 1000.0 if bd is not None else be
            j = bisect_right(starts, bs) - 1
            st["batches"] += 1
            if j < 0:
                st["batches_unattributed"] += 1
                continue
            a = calls[j][4]
            if a is None:
                a = calls[j][4] = [[], [], bs, be]
            for fc in b.get("function_calls") or ():
                a[0].append(sys.intern(fc.get("name") or ""))
                a[1].append(fc.get("status"))
            a[2] = min(a[2], bs)
            a[3] = max(a[3], be)
        turns.append((starts[0], ai, calls))
    turns.sort(key=lambda x: (x[0], x[1]))
    rows = []
    for tix, (_, _, calls) in enumerate(turns):
        prev_tools = False
        for start, end, _, c, a in calls:
            it = c.get("initiator_type")
            kind = "user" if it == "user" else ("tool_result" if prev_tools else "unknown")
            prev_tools = a is not None
            tk = c.get("tokens") or {}
            p, ca, co = tk.get("prompt"), tk.get("cached"), tk.get("completion")
            st["calls"] += 1
            if p is None or co is None:
                st["calls_dropped_null_tokens"] += 1
                continue
            if a is None:
                names, tl, err = [], np.nan, None
            else:
                names, tl = a[0], a[3] - a[2]
                sts = a[1]
                err = True if 2 in sts else (False if 1 in sts else None)
            d = c.get("duration_ms")
            rows.append((start, end, tix, kind, p, ca, co, names, tl, err, c.get("model"),
                         d / 1000.0 if d is not None else np.nan))
    if not rows:
        st["sessions_empty"] += 1
        return
    rows.sort(key=lambda r: (r[0], r[1]))
    t0 = rows[0][0]
    prev_end = None
    for i, r in enumerate(rows):
        out["session_id"].append(sid)
        out["req_idx"].append(i)
        out["turn_idx"].append(r[2])
        out["kind"].append(r[3])
        out["t_abs"].append(r[0])
        out["t_rel"].append(r[0] - t0)
        out["gap_before_s"].append(np.nan if prev_end is None else r[0] - prev_end)
        prev_end = r[1]
        out["in_tokens"].append(r[4])
        ca = r[5]
        out["cached_tokens_reported"].append(-1 if ca is None else ca)
        out["new_tokens"].append(r[4] - ca if (ca is not None and ca <= r[4]) else -1)
        out["out_tokens"].append(r[6])
        out["tool_names"].append(r[7])
        out["tool_latency_s"].append(r[8])
        out["is_error"].append(r[9])
        out["model"].append(r[10])
        out["latency_s"].append(r[11])


def _parse_day(path: str):
    out = collections.defaultdict(list)
    st = collections.Counter()
    st["seg"] = collections.Counter()
    with tarfile.open(path, "r|gz") as t:
        for m in t:
            if not (m.isfile() and m.name.endswith(".jsonl.gz")):
                continue
            with gzip.open(t.extractfile(m), "rb") as f:
                for line in f:
                    if line.strip():
                        st["sessions"] += 1
                        _session(_loads(line), out, st)
    df = pd.DataFrame({k: v for k, v in out.items() if k not in ("tool_names", "is_error")})
    for k in ("cached_tokens_reported", "new_tokens"):
        df[k] = df[k].astype("Int64").mask(df[k] < 0)
    df["is_error"] = pd.array(out["is_error"], dtype="boolean")
    df["tool_names"] = pd.Series(out["tool_names"], dtype=object)
    for k in ("kind", "model", "session_id"):
        df[k] = df[k].astype("category" if k != "session_id" else object)
    return df, st


_CACHE: dict = {}


def _load_all(days=DAYS) -> pd.DataFrame:
    if "df" in _CACHE:
        return _CACHE["df"]
    paths = [str(raw_dir(SOURCE) / f"date.{d}.tar.gz") for d in days]
    parts, stats = [], collections.Counter()
    seg = collections.Counter()
    with ProcessPoolExecutor(max_workers=min(len(paths), 7)) as ex:
        for p, (df, st) in zip(paths, ex.map(_parse_day, paths)):
            seg.update(st.pop("seg"))
            stats.update(st)
            print(f"  parsed {os.path.basename(p)}: {len(df):,} rows", flush=True)
            parts.append(df)
    for k in ("kind", "model"):
        cats = sorted(set().union(*[set(p[k].cat.categories) for p in parts]))
        for p in parts:
            p[k] = p[k].cat.set_categories(cats)
    df = pd.concat(parts, ignore_index=True)
    del parts
    first = df["req_idx"].to_numpy() == 0
    if df.loc[first, "session_id"].duplicated().any():
        raise ValueError("session_id appears in more than one day partition")
    for k in ("kind", "model"):
        df[k] = df[k].astype(object)
    print(f"  stats: {dict(stats)}", flush=True)
    print(f"  message_metadata segment types: {dict(seg.most_common())}", flush=True)
    _CACHE["df"] = df
    return df


def _in_sample(sids: pd.Series) -> np.ndarray:
    return np.fromiter((int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") % 10 == 0
                        for s in sids), dtype=bool, count=len(sids))


def load_full() -> pd.DataFrame:
    df = _load_all()
    return finalize(df, SOURCE)


def load_sample() -> pd.DataFrame:
    df = _load_all()
    u = pd.Series(df["session_id"].unique())
    keep = set(u[_in_sample(u)])
    return finalize(df[df["session_id"].isin(keep)].reset_index(drop=True), SOURCE)


def outputs(argv):
    if "sample" in argv:
        return {"copilot_azure_sample": load_sample}
    return {"copilot_azure_sample": load_sample, "copilot_azure": load_full}
