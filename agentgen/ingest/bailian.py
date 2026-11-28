"""Qwen-Bailian usage traces (github.com/alibaba-edu/qwen-bailian-usagetraces-anon, Git LFS files
`qwen_{traceA,traceB,thinking,coder}_blksz_16.jsonl`; 2-hour samples from one Qwen serving cluster).

Outputs: bailian_traceA (to-C chat), bailian_traceB (to-B API), bailian_thinking, bailian_coder.
Raw row: {chat_id, parent_chat_id (-1 = root), timestamp (s, trace-relative, file starts at 0),
input_length, output_length, type, turn, hash_ids (salted SipHash per 16-token block, remapped to
sequential ints; len(hash_ids) == ceil(input_length/16) on every row)}. Column derivation:

- source            output name (e.g. "bailian_coder")
- client_id         null (README: no user/device linkage)
- session_id        f"{output}:{root chat_id}", root found by following parent_chat_id to -1
                    (every parent exists in its file)
- parent_session_id null (parent_chat_id links turns of one conversation, not subagents)
- req_idx           order inside the session by (turn, timestamp)
- turn_idx          turn - 1
- kind              traceA (chat app; type in text/search/image/file): "user" -- every request of the
                    to-C chat service is a user turn. traceB / thinking / coder: "unknown" (API callers;
                    the trace does not say whether a follow-up is a human turn or a tool result).
- t_abs             timestamp (trace-relative seconds, shared across sessions of one file; the four
                    files are NOT on a common clock)
- t_rel             timestamp - first timestamp of the session
- in_tokens         input_length; out_tokens = output_length
- new_tokens, cached_tokens_reported  null
- hash_ids          REGROUPED from 16-token to 64-token blocks (default): coarse block j is a chained
                    hash of (coarse block j-1, fine ids 4j..4j+3), so two requests share coarse block j
                    iff they share all fine blocks up to 4j+3 (= prefix-cache semantics at 64 tokens; the
                    fine ids themselves are NOT prefix-chained in traceA: 220K ids appear at more than one
                    position). The last coarse block may be partial (as are the fine ones). Ids keep their
                    cross-session identity within a file (shared system prompts are real); files are
                    salted differently so ids never collide across files.
                    Pass `--native` to keep the 16-token ids (block_size 16) instead.
- block_size        64 (or 16 with --native)
- gap_before_s      null: the trace has arrival times only, no completion times. Inter-turn time is
                    available as the diff of t_rel.
- tool_*, is_error  null; model null (single anonymized Qwen cluster)
"""
from __future__ import annotations

import json
from functools import partial

import numpy as np
import pandas as pd

from .common import finalize, raw_dir

SOURCE = "bailian"
TRACES = {"traceA": 1, "traceB": 2, "thinking": 3, "coder": 4}
_MASK = (1 << 63) - 1


def _regroup(ids, factor, salt):
    h = salt
    out = []
    for j in range(0, len(ids), factor):
        h = hash((h,) + tuple(ids[j:j + factor])) & _MASK  # int-tuple hash: deterministic across runs
        out.append(h)
    return np.asarray(out, dtype=np.int64)


def load_trace(trace: str, native: bool = False) -> pd.DataFrame:
    name = f"bailian_{trace}"
    path = raw_dir(SOURCE) / f"qwen_{trace}_blksz_16.jsonl"
    rows = [json.loads(ln) for ln in open(path, encoding="utf-8")]
    parent = {r["chat_id"]: r["parent_chat_id"] for r in rows}

    def root(c):
        seen = 0
        while parent.get(c, -1) != -1:
            c = parent[c]
            seen += 1
            if seen > 10_000:
                raise ValueError("parent cycle")
        return c

    salt = TRACES[trace] << 56
    recs = []
    for r in rows:
        ids = r["hash_ids"]
        recs.append(dict(
            session_id=f"{name}:{root(r['chat_id'])}", turn=r["turn"], t_abs=r["timestamp"],
            in_tokens=r["input_length"], out_tokens=r["output_length"],
            hash_ids=(np.asarray(ids, dtype=np.int64) + (TRACES[trace] << 40)) if native
            else _regroup(ids, 4, salt),
        ))
    df = pd.DataFrame(recs).sort_values(["session_id", "turn", "t_abs"], kind="stable").reset_index(drop=True)
    g = df.groupby("session_id", sort=False)
    df["req_idx"] = g.cumcount()
    df["turn_idx"] = df["turn"] - 1
    df["t_rel"] = df["t_abs"] - g["t_abs"].transform("min")
    df["kind"] = "user" if trace == "traceA" else "unknown"
    df["block_size"] = 16 if native else 64
    df = df.drop(columns=["turn"])
    return finalize(df, name)


def outputs(argv):
    native = "--native" in argv
    names = [a for a in argv if not a.startswith("--")] or list(TRACES)
    return {f"bailian_{t}" + ("_native16" if native else ""): partial(load_trace, t, native) for t in names}
