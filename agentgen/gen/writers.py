"""Trace writers.

* ``write_unified`` writes the unified-schema parquet (hash_ids optional).
* ``write_mooncake`` streams AIPerf's ``mooncake_trace`` JSONL: one row per
  request with ``timestamp`` (int ms since the first request), ``input_length``,
  ``output_length``, ``hash_ids`` and ``session_id``. The hash ids are per-session
  prefix chains (``common.iter_prefix_chains``) at ``block_size`` tokens per
  block. Pass the same value to AIPerf's ``--isl-block-size``, since Mooncake's
  own traces use 512. Rows come out in timestamp order. Mooncake replay is
  open-loop (design doc Sec. 6), so the closed-loop structure survives only as
  the recorded offsets.
"""
from __future__ import annotations

import json

import pandas as pd

from .common import iter_prefix_chains


def write_unified(df: pd.DataFrame, path) -> None:
    df.to_parquet(path, index=False)


def write_mooncake(df: pd.DataFrame, path, block_size: int = 64) -> int:
    d = df.sort_values(["session_id", "req_idx"]).reset_index(drop=True)
    t0 = float(d["t_abs"].min())
    recs = []
    for (_, r), h in zip(d.iterrows(), iter_prefix_chains(d, block_size)):
        recs.append((float(r["t_abs"]), {
            "timestamp": int(round((float(r["t_abs"]) - t0) * 1000)),
            "input_length": int(r["in_tokens"]),
            "output_length": int(r["out_tokens"]),
            "hash_ids": h,
            "session_id": str(r["session_id"]),
        }))
    recs.sort(key=lambda x: x[0])
    with open(path, "w", encoding="utf-8") as f:
        for _, rec in recs:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return len(recs)
