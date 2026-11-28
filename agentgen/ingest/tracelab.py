"""TraceLab v0.0.2 (uw-syfi/TraceLab release asset `syfi_coding_trace.jsonl.gz`).

Raw: one JSON row per LLM round (Claude Code + Codex; 665,453 rounds, 8,058 sessions, 52 users).
No hash ids, no prompt text. Column derivation:

- source            "tracelab"
- client_id         `user` (anonymized developer id)
- session_id        `session_id` (provider-prefixed, e.g. "claude:<uuid>")
- parent_session_id null. TraceLab files subagents as independent top-level sessions with no
                    parent reference; we do NOT guess the link (AIPerf's timing-containment join is
                    a heuristic without ground truth).
- req_idx           rank of `round_index` inside the session (rounds sorted by round_index).
- turn_idx          number of user-initiated rounds (first_input_event_type == "user_message") seen so
                    far in the session, minus 1 (rounds before the first user message get 0).
- kind              first_input_event_type: user_message -> "user", tool_result -> "tool_result",
                    null (round with no input event: 22,752 rows, mostly Codex continuation rounds and
                    Claude parallel rounds) -> "unknown". This is the paper's step trigger definition.
- t_abs             request start, epoch seconds = max timestamp over the round's input events
                    (user_message / tool_result), i.e. when the last piece of input arrived. If the round
                    has no input events: min timestamp over its output events (an upper bound on the
                    send time). Events inside a round are not always time-ordered, hence max/min.
- t_rel             t_abs - min(t_abs) within the session.
- in_tokens         `input_tokens_total` (engine-reported).
- new_tokens        `newly_append_tokens` (engine-reported; in_tokens = prefix_tokens + new_tokens holds
                    for every row).
- cached_tokens_reported  `prefix_tokens`. For Claude rows this equals `claude_cache_read_input_tokens`
                    (verified: equal on every Claude row checked); for Codex it is the engine's cached
                    input count. It is therefore the DEPLOYED cache's hit, not a logical prefix.
- out_tokens        `output_tokens` (Codex: includes reasoning tokens as reported by the engine).
- hash_ids, block_size  null (no content identity). Use cachesim.synthesize_hash_ids.
- gap_before_s      t_abs(this) - t_end(previous round), t_end = max timestamp over the previous round's
                    output events (reasoning / text / tool_call / usage_report). Null for the first round
                    or when the previous round has no output event. Negative values (overlapping
                    rounds) are kept as-is.
- tool_names        `tools[].tool_name` of the tools emitted BY THIS round's response (their results are
                    the input of a later round). Empty list when none.
- tool_latency_s    wall span of those tools: max(result_at) - min(emitted_at), seconds; null if no tool
                    or no result_at.
- is_error          any(tools[].is_error) for those tools; null if no tools.
- model             `model`.
- latency_s         t_end(this) - t_abs(this) (null if no output event or negative).
"""
from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd

from .common import finalize, iso_to_epoch, raw_dir

SOURCE = "tracelab"
FILE = "syfi_coding_trace.jsonl.gz"
_IN = ("user_message", "tool_result")
_KIND = {"user_message": "user", "tool_result": "tool_result"}


def _parse(r: dict) -> dict:
    tin, tout = [], []
    for e in r.get("timing_events") or []:
        ts = iso_to_epoch(e.get("timestamp"))
        if ts is None:
            continue
        (tin if e["event_type"] in _IN else tout).append(ts)
    start = max(tin) if tin else (min(tout) if tout else None)
    end = max(tout) if tout else None
    tools = r.get("tools") or []
    names = [t.get("tool_name") for t in tools]
    em = [iso_to_epoch(t.get("emitted_at")) for t in tools]
    rs = [iso_to_epoch(t.get("result_at")) for t in tools]
    em = [x for x in em if x is not None]
    rs = [x for x in rs if x is not None]
    tl = (max(rs) - min(em)) if (em and rs) else None
    errs = [t.get("is_error") for t in tools if t.get("is_error") is not None]
    return dict(
        client_id=r.get("user"), session_id=r["session_id"], round_index=r["round_index"],
        fiet=r.get("first_input_event_type"), start=start, end=end,
        in_tokens=r["input_tokens_total"], new_tokens=r["newly_append_tokens"],
        cached_tokens_reported=r["prefix_tokens"], out_tokens=r["output_tokens"],
        tool_names=names, tool_latency_s=tl, is_error=(any(errs) if errs else None),
        model=r.get("model"),
    )


def load(path=None) -> pd.DataFrame:
    path = path or raw_dir(SOURCE) / FILE
    rows = [_parse(json.loads(ln)) for ln in gzip.open(path, "rt", encoding="utf-8")]
    df = pd.DataFrame(rows)
    df = df.sort_values(["session_id", "round_index"], kind="stable").reset_index(drop=True)
    g = df.groupby("session_id", sort=False)
    df["req_idx"] = g.cumcount()
    df["kind"] = df["fiet"].map(_KIND).fillna("unknown")
    is_user = (df["fiet"] == "user_message").astype(int)
    df["turn_idx"] = (is_user.groupby(df["session_id"]).cumsum() - 1).clip(lower=0)
    if df["start"].isna().any():
        raise ValueError("rounds without any timestamp")
    df["t_abs"] = df["start"]
    df["t_rel"] = df["start"] - g["start"].transform("min")
    prev_end = g["end"].shift(1)
    df["gap_before_s"] = df["start"] - prev_end
    lat = df["end"] - df["start"]
    df["latency_s"] = lat.where(lat >= 0)
    df["parent_session_id"] = None
    df["hash_ids"] = None
    df["block_size"] = None
    df = df.drop(columns=["fiet", "start", "end", "round_index"])
    return finalize(df, SOURCE)
