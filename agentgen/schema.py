"""Unified per-request schema shared by every loader, the cache simulator and the generators.

One row = one LLM request. See CONTRACT.md. Missing information is null (never fabricated).

Core columns (CONTRACT.md):
    source                 str     dataset tag, e.g. "tracelab", "weka", "bailian_traceA"
    client_id              str?    user / account / client; null when the trace has none
    session_id             str     session (agent run / conversation); globally unique within source
    parent_session_id      str?    for subagent child sessions: the spawning session
    req_idx                int     0-based position of the request inside its session (time order)
    turn_idx               int?    0-based user-turn index inside the session (null if unknown)
    kind                   str     one of KINDS
    t_abs                  float?  request start in seconds, on a clock shared across sessions
                                   (epoch seconds or trace-relative); null when no shared clock
    t_rel                  float   seconds since the session's first request
    in_tokens              int     total prompt tokens of the request
    new_tokens             int?    tokens appended beyond the reported/recorded reusable prefix
    cached_tokens_reported int?    provider-reported cache-read tokens (null if not reported)
    out_tokens             int     completion tokens
    hash_ids               list[int64]?  prefix-block hash ids (namespaced so that ids never collide
                                   across sessions unless the trace says they share content)
    block_size             int?    tokens per hash block
    gap_before_s           float?  idle time between the end of the previous request in the same
                                   session and the start of this one (null for the first request or
                                   when not derivable). Can be negative when rounds overlap.
    tool_names             list[str]?  tools invoked by THIS request's response (see loader docs)
    tool_latency_s         float?  wall time of those tools (loader defines exactly)
    is_error               bool?   any of those tools errored

Extension columns (optional, nullable; added by some loaders):
    model                  str?    model name (anonymized in some sources)
    latency_s              float?  request start -> last output event (end-to-end service time)
    ttft_s                 float?  time to first token
    t_root_rel             float?  seconds since the ROOT session's first request (lets subagent
                                   children be placed on the parent's timeline when t_abs is null)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KINDS = ("user", "tool_result", "subagent", "compaction", "unknown")

# name -> (pyarrow type, nullable)
CORE = {
    "source": (pa.string(), False),
    "client_id": (pa.string(), True),
    "session_id": (pa.string(), False),
    "parent_session_id": (pa.string(), True),
    "req_idx": (pa.int64(), False),
    "turn_idx": (pa.int64(), True),
    "kind": (pa.string(), False),
    "t_abs": (pa.float64(), True),
    "t_rel": (pa.float64(), False),
    "in_tokens": (pa.int64(), False),
    "new_tokens": (pa.int64(), True),
    "cached_tokens_reported": (pa.int64(), True),
    "out_tokens": (pa.int64(), False),
    "hash_ids": (pa.list_(pa.int64()), True),
    "block_size": (pa.int64(), True),
    "gap_before_s": (pa.float64(), True),
    "tool_names": (pa.list_(pa.string()), True),
    "tool_latency_s": (pa.float64(), True),
    "is_error": (pa.bool_(), True),
}
EXTENSIONS = {
    "model": (pa.string(), True),
    "latency_s": (pa.float64(), True),
    "ttft_s": (pa.float64(), True),
    "t_root_rel": (pa.float64(), True),
}
COLUMNS = list(CORE)
ALL = {**CORE, **EXTENSIONS}
_INT = {k for k, (t, _) in ALL.items() if pa.types.is_integer(t)}
_FLOAT = {k for k, (t, _) in ALL.items() if pa.types.is_floating(t)}


def arrow_schema(cols) -> pa.Schema:
    return pa.schema([pa.field(c, ALL[c][0], nullable=ALL[c][1]) for c in cols])


def empty_frame(extensions=()) -> pd.DataFrame:
    cols = COLUMNS + list(extensions)
    return pd.DataFrame({c: pd.Series(dtype=object) for c in cols})


def _list_array(values, typ) -> pa.Array:
    """Build a ListArray from a sequence of (np.ndarray | list | None) without per-element boxing."""
    n = len(values)
    lens = np.zeros(n, dtype=np.int64)
    valid = np.ones(n, dtype=bool)
    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            valid[i] = False
        else:
            lens[i] = len(v)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    if pa.types.is_integer(typ.value_type):
        parts = [np.asarray(v, dtype=np.int64) for v, ok in zip(values, valid) if ok and len(v)]
        flat = pa.array(np.concatenate(parts) if parts else np.zeros(0, np.int64), type=pa.int64())
    else:
        flat = pa.array([x for v, ok in zip(values, valid) if ok for x in v], type=typ.value_type)
    mask = pa.array(~valid)
    if offsets[-1] < 2**31 - 1:
        return pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), flat, mask=mask)
    # >2^31 flattened values: write as chunks of ordinary lists
    raise OverflowError("list column too large for one chunk; use write_parquet(chunked)")


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Cast scalar columns to the canonical pandas dtypes (nullable Int64, float64, string, boolean)."""
    df = df.copy()
    for c in df.columns:
        if c not in ALL:
            continue
        if c in _INT:
            df[c] = pd.to_numeric(df[c]).astype("Int64")
        elif c in _FLOAT:
            df[c] = pd.to_numeric(df[c]).astype("float64")
        elif c == "is_error":
            df[c] = df[c].astype("boolean")
        elif ALL[c][0] == pa.string():
            df[c] = df[c].astype("string")
    return df


def validate(df: pd.DataFrame, strict_extensions: bool = False) -> list[str]:
    """Check a unified frame; raise ValueError listing every problem found. Returns warnings."""
    errs, warns = [], []
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        errs.append(f"missing columns: {missing}")
    extra = [c for c in df.columns if c not in ALL]
    if extra:
        (errs if strict_extensions else warns).append(f"non-schema columns: {extra}")
    present = [c for c in COLUMNS if c in df.columns]
    for c in present:
        if not CORE[c][1] and df[c].isna().any():
            errs.append(f"{c}: {int(df[c].isna().sum())} nulls in non-nullable column")
    if "kind" in df:
        bad = set(df["kind"].dropna().unique()) - set(KINDS)
        if bad:
            errs.append(f"kind: unknown values {sorted(bad)}")
    for c in ("in_tokens", "out_tokens", "new_tokens", "cached_tokens_reported"):
        if c in df and (pd.to_numeric(df[c]) < 0).any():
            errs.append(f"{c}: negative values")
    if {"session_id", "req_idx"} <= set(df.columns):
        if df.duplicated(["session_id", "req_idx"]).any():
            errs.append("duplicate (session_id, req_idx)")
        g = df.groupby("session_id", sort=False)["req_idx"]
        if ((g.transform("min") != 0) | (g.transform("max") != g.transform("size") - 1)).any():
            errs.append("req_idx is not 0..n-1 inside every session")
    if "t_rel" in df and (pd.to_numeric(df["t_rel"]) < -1e-6).any():
        errs.append("t_rel: negative values")
    if {"hash_ids", "block_size"} <= set(df.columns):
        has = df["hash_ids"].notna()
        if (has & df["block_size"].isna()).any():
            errs.append("rows with hash_ids but null block_size")
    if errs:
        raise ValueError("schema validation failed:\n  " + "\n  ".join(errs))
    return warns


def _to_table(df: pd.DataFrame, cols) -> pa.Table:
    arrays = []
    for c in cols:
        typ = ALL[c][0]
        if pa.types.is_list(typ):
            arrays.append(_list_array(list(df[c].values), typ))
        else:
            s = df[c]
            if c in _INT:
                s = pd.to_numeric(s).astype("Int64")
            elif c in _FLOAT:
                s = pd.to_numeric(s).astype("float64")
            elif c == "is_error":
                s = s.astype("boolean")
            else:
                s = s.astype("string")
            arrays.append(pa.Array.from_pandas(s, type=typ))
    return pa.Table.from_arrays(arrays, schema=arrow_schema(cols))


def write_parquet(df: pd.DataFrame, path, chunk_rows: int = 100_000) -> None:
    """Validate and write with the canonical Arrow schema (list columns built efficiently)."""
    validate(df)
    cols = [c for c in ALL if c in df.columns]
    df = df.reset_index(drop=True)
    with pq.ParquetWriter(path, arrow_schema(cols), compression="zstd") as w:
        for a in range(0, max(len(df), 1), chunk_rows):
            w.write_table(_to_table(df.iloc[a:a + chunk_rows], cols))


def read_parquet(path, columns=None) -> pd.DataFrame:
    """Read a processed source. List columns come back as numpy arrays (object dtype)."""
    return pq.read_table(path, columns=columns).to_pandas()
