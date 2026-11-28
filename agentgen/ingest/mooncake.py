"""Mooncake FAST'25 traces (kvcache-ai/Mooncake `FAST25-release/traces/`):
`conversation_trace.jsonl` -> output `mooncake_conversation`, `toolagent_trace.jsonl` -> `mooncake_toolagent`.

Raw: one JSON line per request {timestamp (ms since trace start), input_length, output_length,
hash_ids}. hash_ids are 512-token prefix blocks (len(hash_ids) == ceil(input_length / 512) on every
row of both files); ids are GLOBAL within a file (the same id in two requests means the same block
content, e.g. id 0 is a shared system-prompt block: first id of 100% of conversation rows, 46% of
toolagent rows). The two files use separate id spaces (both start at 0); never mix them. Both files
span 0 .. 3,536,999 ms (~59 min), are time-sorted, and ~70% of timestamps are whole seconds
(1,180 distinct values). There is no session / conversation / user id. Column derivation:

- source            "mooncake_conversation" / "mooncake_toolagent"
- client_id         null (not in the trace)
- session_id        f"{source}:{line_no}" (0-based line number): every request is its own session,
                    because the trace carries no session id. Do NOT read session statistics from it.
- parent_session_id null
- req_idx           0
- kind              mooncake_conversation: "user" (each request of a chat service is a user turn);
                    mooncake_toolagent: "unknown" (agent calls may be triggered by tool results; not marked)
- turn_idx          conversation: 0 (one user turn per single-request session); toolagent: null
- t_abs             timestamp / 1000 (trace-relative seconds, shared by all rows of the file)
- t_rel             0 (single-request sessions)
- in_tokens         input_length;  out_tokens  output_length
- new_tokens, cached_tokens_reported  null
- hash_ids          hash_ids as given (NOT namespaced: cross-request identity is real, so use the
                    cache simulator with scope="global"). Last block is partial when
                    input_length % 512 != 0.
- block_size        512
- gap_before_s      null (no previous request in the session)
- tool_names, tool_latency_s, is_error, model  null (not in the trace)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import finalize, raw_dir

FILES = {"mooncake_conversation": "conversation_trace.jsonl",
         "mooncake_toolagent": "toolagent_trace.jsonl"}


def _load(name: str) -> pd.DataFrame:
    rows = []
    with open(raw_dir("mooncake") / FILES[name], encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            h = np.asarray(r["hash_ids"], dtype=np.int64)
            assert len(h) == -(-r["input_length"] // 512), i
            rows.append((f"{name}:{i}", r["timestamp"] / 1000.0, r["input_length"],
                         r["output_length"], h))
    df = pd.DataFrame(rows, columns=["session_id", "t_abs", "in_tokens", "out_tokens", "hash_ids"])
    df["req_idx"] = 0
    conv = name == "mooncake_conversation"
    df["kind"] = "user" if conv else "unknown"
    df["turn_idx"] = 0 if conv else None
    df["t_rel"] = 0.0
    df["block_size"] = 512
    return finalize(df, name)


def outputs(argv=()):
    return {n: (lambda n=n: _load(n)) for n in FILES}
