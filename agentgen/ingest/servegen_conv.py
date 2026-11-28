"""Alibaba ServeGen multi-turn conversations (alibaba/ServeGen `data/conversations`,
`conversations_hashed.json`) -> output `servegen_conv`.

Raw: a JSON list of 1,616 conversations (5,720 turns; 2..45 turns, median 2), each a list of turns
{turn, timestamp (epoch s, ms precision), input_token_count, output_token_count, input_tokens
[hashed token ids], output_tokens [hashed token ids]}. Turns are numbered 0..n-1 and time-sorted in
every conversation. Timestamps span 2025-02-16 16:01 .. 2025-02-17 15:57 UTC (~1 day).

input_tokens semantics (checked on every turn): `output_tokens` is the full completion
(len == output_token_count on 100% of turns), but `input_tokens` is ONLY the new user message, not
the prompt the model saw: len(input_tokens) < input_token_count on 100% of turns (median gap 7.6k
tokens, up to 262k), and turn k's input_tokens starts with turn k-1's in only 137/4,104 cases (short
repeated messages). The prompt also cannot be reconstructed from history: input_token_count_k -
(input_token_count_{k-1} + output_token_count_{k-1} + len(input_tokens_k)) has median +2,076 and is
negative in 17% of turn pairs (-9.7k at p1), i.e. the served prompt contains content not in the
release (system prompt / retrieved or attached documents) and history is sometimes truncated or
rewritten. Hence hash_ids are left NULL: building them from the visible ids would invent the
missing prefix. (Use cachesim.synthesize_hash_ids, which documents its own assumption.)

Column derivation:
- source            "servegen_conv"
- client_id         null (no user id in the release)
- session_id        f"servegen_conv:{i}", i = 0-based index of the conversation in the JSON list
- parent_session_id null
- req_idx           position in the conversation (= `turn`; asserted equal)
- turn_idx          req_idx (every request is a user turn)
- kind              "user"
- t_abs             `timestamp` (epoch seconds, UTC)
- t_rel             timestamp - timestamp of turn 0
- in_tokens         input_token_count;  out_tokens  output_token_count
- new_tokens, cached_tokens_reported  null (unknown: see above)
- hash_ids, block_size  null (see above)
- gap_before_s      null: the response end time is not recorded, so idle time (end of previous
                    response -> next request) is unknown. Inter-turn START spacing is diff(t_rel)
                    (median 308 s, p10 55 s, p90 3,229 s, min 0.12 s) and is an upper bound on it.
- tool_names, tool_latency_s, is_error, model  null
"""
from __future__ import annotations

import json

import pandas as pd

from .common import finalize, raw_dir

SOURCE = "servegen_conv"
FILE = "conversations_hashed.json"


def load(path=None) -> pd.DataFrame:
    path = path or raw_dir(SOURCE) / FILE
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for i, conv in enumerate(data):
        conv = sorted(conv, key=lambda t: t["turn"])
        t0 = conv[0]["timestamp"]
        for k, t in enumerate(conv):
            assert t["turn"] == k, (i, k)
            rows.append((f"{SOURCE}:{i}", k, k, t["timestamp"], t["timestamp"] - t0,
                         t["input_token_count"], t["output_token_count"]))
    df = pd.DataFrame(rows, columns=["session_id", "req_idx", "turn_idx", "t_abs", "t_rel",
                                     "in_tokens", "out_tokens"])
    df["kind"] = "user"
    return finalize(df, SOURCE)
