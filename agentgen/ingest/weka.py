"""Weka CC traces (Claude Code sessions with subagents), two variants of the same build:

    variant  HF dataset                                  raw dir             source / parquet stem
    "256k"   semianalysisai/cc-traces-weka-062126-256k   data/raw/weka       weka        (default)
    "full"   semianalysisai/cc-traces-weka-062126        data/raw/weka_full  weka_full

`python -m agentgen.ingest weka` rebuilds the 256k variant, `... weka --full` the full release,
`... weka --both` both. The two files have the same layout and the same 393 root sessions and
1,697 subagents; the 256k variant drops every request with input+output > 256K tokens, the full
release only those with input > 990,016 (see data/processed/STATUS.md, entry weka_full). Both
keep the surviving requests at their original timestamps, so a gap can span a removed request.
The column derivation below is identical for both variants.

Raw: one JSON line per Claude Code session: {id, models, block_size=64, hash_id_scope="local",
requests[]}. A request is {t, model, in, out, hash_ids, api_time, ttft, think_time, type in {s, n}};
a `type == "subagent"` entry instead carries {agent_id, subagent_type, duration_ms, status,
requests[]} with the subagent's own requests (same field set). Column derivation:

- source            "weka" (256k variant) or "weka_full" (full release)
- client_id         null (no user identity in the release)
- session_id        root: `id`; subagent child: f"{id}/{agent_id}" (one child session per subagent
                    entry; nested subagents, if any, are flattened recursively the same way)
- parent_session_id null for roots; the spawning session's session_id for children
- req_idx           position in the session's own request list after removing subagent entries,
                    stable-sorted by t
- turn_idx          null (the trace does not mark user turns)
- kind              "subagent" for the first request of a child session, else "unknown". Weka's `type`
                    (s/n) is a streaming flag, not a trigger, and there is no user/tool marker.
- t_abs             null: `t` is relative to the root session's start; sessions share no clock.
- t_rel             t - t(first request of this session)
- t_root_rel        t as given (seconds since the ROOT session start; places children on the parent's
                    timeline)
- in_tokens         `in` = (#64-token hash blocks) x 64. Block-rounded, NOT a tokenizer count (README:
                    tracks ~1.00x the billed input on average, overcounts in the heavy-cache tail).
- new_tokens        null (not recorded; derive from hash_ids via cachesim if needed)
- cached_tokens_reported null
- out_tokens        `out`
- hash_ids          `hash_ids` namespaced per ROOT session: (root_index << 32) | local_id. hash_id_scope
                    is "local", so ids carry no cross-session identity; children share the root's
                    namespace (their ids continue the root's numbering), so parent/child sharing, if any,
                    is preserved.
- block_size        64
- gap_before_s      t_k - (t_{k-1} + api_time_{k-1}) within the flattened session (previous request's
                    end -> this start); null for the first request. Can be negative (overlapping
                    requests). NOT Weka's `think_time`: think_time equals max(0, this) on 91% of main-agent
                    rows but differs when a subagent ran in between (it appears to be measured from the
                    latest event incl. subagent completion) and is 0 on 54% of subagent rows. The 256k
                    filter dropped requests with input+output > 256K, so a gap may span a removed request.
                    Negative gaps (2.6% of main-stream pairs in the full release, 3.9% in the 256k
                    variant, 12% inside subagents) are mostly real parallel requests (small side calls,
                    forks), not a recording artifact: a session is not a strictly serial chain. Compute
                    in-flight concurrency by sweeping [t_root_rel, t_root_rel + latency_s) over all rows
                    of a root, not from this column (details: STATUS.md, entry weka_full).
- tool_names, tool_latency_s, is_error  null
- model             `model`; latency_s = `api_time`; ttft_s = `ttft`
"""
from __future__ import annotations

import functools
import json

import numpy as np
import pandas as pd

from .common import finalize, namespaced, raw_dir

SOURCE = "weka"
FILE = "traces.jsonl"
# variant -> (source tag = raw dir name = parquet stem, HF dataset)
VARIANTS = {
    "256k": ("weka", "semianalysisai/cc-traces-weka-062126-256k"),
    "full": ("weka_full", "semianalysisai/cc-traces-weka-062126"),
}


def _flatten(reqs, sid, parent, ns, out):
    own, subs = [], []
    for q in reqs:
        (subs if q.get("type") == "subagent" else own).append(q)
    own.sort(key=lambda q: q["t"])
    t0 = own[0]["t"] if own else None
    for i, q in enumerate(own):
        out.append(dict(
            session_id=sid, parent_session_id=parent, req_idx=i,
            kind="subagent" if (parent is not None and i == 0) else "unknown",
            t_rel=q["t"] - t0, t_root_rel=q["t"], in_tokens=q["in"], out_tokens=q["out"],
            hash_ids=namespaced(ns, q["hash_ids"]), block_size=64,
            gap_before_s=(q["t"] - (own[i - 1]["t"] + own[i - 1]["api_time"]) if i > 0 else None),
            model=q.get("model"), latency_s=q.get("api_time"), ttft_s=q.get("ttft"),
        ))
    for s in subs:
        _flatten(s.get("requests") or [], f"{sid}/{s['agent_id']}", sid, ns, out)


def load(path=None, variant: str = "256k") -> pd.DataFrame:
    source = VARIANTS[variant][0]
    path = path or raw_dir(source) / FILE
    out = []
    with open(path, encoding="utf-8") as f:
        for ns, ln in enumerate(f):
            r = json.loads(ln)
            assert r.get("block_size") == 64 and r.get("hash_id_scope") == "local", r.get("id")
            _flatten(r["requests"], r["id"], None, ns, out)
    df = pd.DataFrame(out)
    for c in ("client_id", "turn_idx", "t_abs", "new_tokens", "cached_tokens_reported",
              "tool_names", "tool_latency_s", "is_error"):
        df[c] = None
    return finalize(df, source)


def outputs(argv=()) -> dict:
    """CLI hook for `python -m agentgen.ingest weka [--full | --both]` (default: 256k only)."""
    argv = list(argv)
    unknown = [a for a in argv if a not in ("--full", "--both")]
    if unknown:
        raise SystemExit(f"weka: unknown arguments {unknown}; use --full or --both")
    variants = ["256k", "full"] if "--both" in argv else ["full"] if "--full" in argv else ["256k"]
    return {VARIANTS[v][0]: functools.partial(load, variant=v) for v in variants}
