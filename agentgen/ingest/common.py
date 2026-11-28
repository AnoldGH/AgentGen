"""Shared helpers for loaders."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def raw_dir(source: str) -> Path:
    return RAW / source


def out_path(name: str) -> Path:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    return PROCESSED / f"{name}.parquet"


def iso_to_epoch(s: str | None) -> float | None:
    """'2026-05-31T14:18:50.524Z' -> epoch seconds (UTC)."""
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def namespaced(ns: int, ids) -> np.ndarray:
    """Make session-local hash ids globally unique: (ns << 32) | local_id."""
    a = np.asarray(ids, dtype=np.int64)
    if a.size and (a.min() < 0 or a.max() >= 2**32):
        raise ValueError("local hash id out of 32-bit range")
    return (np.int64(ns) << np.int64(32)) | a


def regroup_hash_ids(ids, factor: int, salt: int = 0) -> np.ndarray:
    """Regroup fine-grained prefix block ids into blocks `factor` times larger.

    New block j = chained hash of (new block j-1, fine ids [j*factor, (j+1)*factor)). The final
    group may hold fewer than `factor` fine ids (a partial block, as in the source). Chaining makes
    the new id depend on the whole prefix, so two requests share coarse block j iff they share all
    fine blocks 0..(j+1)*factor-1, which is the prefix-cache semantics at the coarse size.
    Uses a deterministic 64-bit mix (splitmix64) so results are reproducible.
    """
    a = np.asarray(ids, dtype=np.uint64)
    n = len(a)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    m = (n + factor - 1) // factor
    pad = np.zeros(m * factor, dtype=np.uint64)
    pad[:n] = a + np.uint64(1)  # +1 so padding (0) differs from a real id 0
    g = pad.reshape(m, factor)
    out = np.empty(m, dtype=np.uint64)
    h = np.uint64(salt) ^ np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        for j in range(m):
            for x in g[j]:
                h = _mix(h ^ x)
            out[j] = h
    return (out >> np.uint64(1)).astype(np.int64)  # keep non-negative int64


def _mix(z):
    z = (z + np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def finalize(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Add missing core columns as null, order columns, sort, recompute req_idx sanity."""
    from agentgen.schema import ALL, COLUMNS, coerce
    df = df.copy()
    df["source"] = source
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = None
    cols = [c for c in ALL if c in df.columns]
    return coerce(df[cols])
