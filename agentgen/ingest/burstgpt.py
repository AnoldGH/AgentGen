"""BurstGPT v2.0 (HPMLL/BurstGPT release v2.0, `BurstGPT_{1,2,3}.csv`, the WITH-failures files)
-> output `burstgpt`.

Raw (Azure OpenAI GPT usage at a university campus). Files 1 and 2 have columns
`Timestamp, Model, Request tokens, Response tokens, Total tokens, Log Type`; file 3 adds
`Session ID` and `Elapsed time`. Rows: 1,429,737 / 3,858,436 / 5,344,021 (10,632,194 total).
Timestamp = request submission time, integer seconds since 0:00 of the first day (README;
local time zone, no absolute date published). Files are each time-sorted and do NOT overlap:
file 1 = 5 .. 5,269,973 s, file 2 = 5,270,414 .. 10,454,395 s (file 2 directly continues file 1:
121 consecutive days together), file 3 = 19,440,110 .. 28,943,983 s (exactly 110 days starting at
day 225.0, i.e. a ~104-day hole after file 2). We assume, as the README's definition implies, that
all three share the same origin, and keep the raw Timestamp; do not treat the hole as idle traffic.
Log Type is "Conversation log" (ChatGPT-style web conversations) or "API log". Total tokens ==
Request + Response on every row. Response tokens == 0 marks a failed request (README): 1.8% / 1.9%
/ 7.3% of rows; ALL rows are kept (filter out_tokens == 0 to drop failures). Request tokens == 0
occurs on 25k / 74k / 388k rows (kept as-is). Column derivation:

- source            "burstgpt"
- client_id         null (no user id)
- session_id        file 3 Conversation logs: f"burstgpt:conv:{Session ID}" (README: same Session ID =
                    same conversation; 55,920 sessions, 1..436 requests, mean 4.2; Session ID is
                    present on 100% of file-3 conversation rows and 0% of API rows).
                    All other rows (files 1-2, which have no Session ID, and all API logs) are their
                    own session: f"burstgpt:conv:{i}" / f"burstgpt:api:{i}", i = 0-based row index in
                    the concatenation file1+file2+file3. Prefix encodes Log Type for filtering; numeric
                    suffixes never collide with the UUID session ids.
- parent_session_id null
- req_idx           rank by Timestamp inside the session (stable on file order; no ties in-session)
- kind              Conversation log: "user" (each request of a chat service is a user turn; may
                    include regenerations, which the trace does not distinguish); API log: "unknown"
- turn_idx          Conversation log: req_idx (every request is a user turn); API log: null
- t_abs             Timestamp (trace-relative seconds, shared by all rows; integer resolution)
- t_rel             Timestamp - first Timestamp of the session (0 for single-request sessions)
- in_tokens         Request tokens;  out_tokens  Response tokens (0 = failure, see above)
- new_tokens, cached_tokens_reported, hash_ids, block_size  null (no content identity)
- gap_before_s      file-3 conversation sessions only: Timestamp_k - (Timestamp_{k-1} +
                    Elapsed time_{k-1}) (README: Elapsed time = submission -> system response).
                    Integer-second resolution; 0.05% are negative (overlapping requests), kept.
                    Null for the first request and for all single-request sessions.
- latency_s         Elapsed time (file 3 only, integer seconds, median 0; README: NOT the TTFT);
                    null for files 1-2
- model             Model ("ChatGPT" = GPT-3.5, "GPT-4"); 3,950 conversation sessions mix both
- tool_names, tool_latency_s, is_error  null (is_error is about tools; failures are out_tokens == 0)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import finalize, raw_dir

SOURCE = "burstgpt"
FILES = ["BurstGPT_1.csv", "BurstGPT_2.csv", "BurstGPT_3.csv"]
_TYPE = {"Conversation log": "conv", "API log": "api"}


def load() -> pd.DataFrame:
    parts = []
    for f in FILES:
        d = pd.read_csv(raw_dir(SOURCE) / f)
        if "Session ID" not in d:
            d["Session ID"] = None
            d["Elapsed time"] = np.nan
        assert set(d["Log Type"].unique()) <= set(_TYPE), f
        assert (d["Timestamp"].diff().dropna() >= 0).all(), f
        parts.append(d[["Timestamp", "Session ID", "Elapsed time", "Model", "Request tokens",
                        "Response tokens", "Log Type"]])
    d = pd.concat(parts, ignore_index=True)
    del parts
    typ = d["Log Type"].map(_TYPE)
    sid = d["Session ID"]
    has = sid.notna()
    session_id = ("burstgpt:" + typ + ":" + pd.Series(np.arange(len(d))).astype(str))
    session_id[has] = "burstgpt:" + typ[has] + ":" + sid[has].astype(str)
    df = pd.DataFrame({
        "session_id": session_id,
        "t_abs": d["Timestamp"].astype(float),
        "in_tokens": d["Request tokens"].to_numpy(),
        "out_tokens": d["Response tokens"].to_numpy(),
        "latency_s": d["Elapsed time"].astype(float),
        "model": d["Model"],
    })
    del d, sid, session_id
    # req_idx / t_rel / gap within multi-request sessions (only file-3 conversations)
    df["req_idx"] = 0
    df["t_rel"] = 0.0
    df["gap_before_s"] = np.nan
    m = df.index[has.to_numpy()]
    s = df.loc[m].sort_values("t_abs", kind="stable")
    g = s.groupby("session_id", sort=False)
    s["req_idx"] = g.cumcount()
    s["t_rel"] = s["t_abs"] - g["t_abs"].transform("min")
    prev_end = g["t_abs"].shift() + g["latency_s"].shift()
    s["gap_before_s"] = s["t_abs"] - prev_end
    df.loc[s.index, ["req_idx", "t_rel", "gap_before_s"]] = s[["req_idx", "t_rel", "gap_before_s"]]
    conv = (typ == "conv").to_numpy()
    df["kind"] = np.where(conv, "user", "unknown")
    df["turn_idx"] = df["req_idx"].where(conv)
    return finalize(df, SOURCE)
