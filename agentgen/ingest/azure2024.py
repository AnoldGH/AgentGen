"""Azure LLM inference trace 2024 (Azure/AzurePublicDataset, `AzureLLMInferenceTrace_{conv,code}_1week.csv`)
-> outputs `azure2024_conv`, `azure2024_code`.

Raw: CSV with header `TIMESTAMP,ContextTokens,GeneratedTokens`, one row per request, one week of
production traffic (conv: 2024-05-12 .. 2024-05-18 UTC, 27,303,999 rows; code: 2024-05-10 ..
2024-05-16 UTC, 16,803,695 rows; the two weeks overlap only on 05-12..05-16). TIMESTAMP is an ISO string with explicit
UTC offset "+00:00" and microsecond precision (e.g. "2024-05-12 00:00:00.001163+00:00"); a few rows
have no fractional part ("2024-05-12 00:35:42+00:00"), which we parse as .000000. There is no
session, user, model or content identity. Column derivation:

- source            "azure2024_conv" / "azure2024_code"
- client_id         null (not in the trace)
- session_id        f"{source}:{i}", i = 0-based data-row index in the CSV: every request is its own
                    session (no session id in the trace). Do NOT read session statistics from it.
- parent_session_id null;  req_idx 0
- kind              azure2024_conv: "user" (each request of a chat service is a user turn);
                    azure2024_code: "unknown" (code-completion calls carry no trigger info)
- turn_idx          azure2024_conv: 0 (one user turn per single-request session); code: null
- t_abs             TIMESTAMP as epoch seconds (UTC, float64; microsecond resolution is kept to
                    ~0.5 us at 1.7e9 s)
- t_rel             0 (single-request sessions);  gap_before_s  null
- in_tokens         ContextTokens;  out_tokens  GeneratedTokens
- new_tokens, cached_tokens_reported, hash_ids, block_size  null (no content identity)
- tool_names, tool_latency_s, is_error, model  null
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import finalize, raw_dir

FILES = {"azure2024_conv": "AzureLLMInferenceTrace_conv_1week.csv",
         "azure2024_code": "AzureLLMInferenceTrace_code_1week.csv"}


def _load(name: str) -> pd.DataFrame:
    raw = pd.read_csv(raw_dir("azure2024") / FILES[name],
                      dtype={"TIMESTAMP": str, "ContextTokens": np.int64, "GeneratedTokens": np.int64})
    assert list(raw.columns) == ["TIMESTAMP", "ContextTokens", "GeneratedTokens"], raw.columns
    ts = pd.to_datetime(raw["TIMESTAMP"], format="ISO8601", utc=True)
    assert ts.notna().all()
    n = len(raw)
    df = pd.DataFrame({
        "session_id": pd.Series(np.arange(n)).astype(str).radd(f"{name}:"),
        "req_idx": np.zeros(n, np.int64),
        "kind": "user" if name == "azure2024_conv" else "unknown",
        "t_abs": ts.astype("int64").to_numpy() / 1e9,
        "t_rel": np.zeros(n),
        "in_tokens": raw["ContextTokens"].to_numpy(),
        "out_tokens": raw["GeneratedTokens"].to_numpy(),
    })
    if name == "azure2024_conv":
        df["turn_idx"] = np.zeros(n, np.int64)
    del raw, ts
    return finalize(df, name)


def outputs(argv=()):
    names = [a for a in argv if a in FILES] or list(FILES)
    return {n: (lambda n=n: _load(n)) for n in names}
