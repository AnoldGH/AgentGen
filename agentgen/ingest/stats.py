"""Summaries of processed parquet files for data/processed/STATUS.md.

python -m agentgen.ingest.stats [name ...]   (prints a markdown block per file)
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

import pyarrow.parquet as pq

from agentgen.schema import ALL
from .common import PROCESSED


def summarize(name: str) -> str:
    p = PROCESSED / f"{name}.parquet"
    cols = [c for c in pq.read_schema(p).names if c != "hash_ids" and c != "tool_names"]
    df = pq.read_table(p, columns=cols).to_pandas()
    hs = pq.read_table(p, columns=["hash_ids"]).column(0)
    n = len(df)
    lines = [f"- rows: {n:,}; sessions: {df['session_id'].nunique():,}; "
             f"clients: {df['client_id'].nunique() if df['client_id'].notna().any() else 'null'}; "
             f"child sessions (parent_session_id set): {df.loc[df.parent_session_id.notna(), 'session_id'].nunique():,}"]
    if df["t_abs"].notna().any():
        a, b = df["t_abs"].min(), df["t_abs"].max()
        if a > 1e9:
            f = lambda x: datetime.fromtimestamp(x, timezone.utc).strftime("%Y-%m-%d %H:%M")
            lines.append(f"- t_abs span: {f(a)} .. {f(b)} UTC ({(b - a) / 86400:.1f} days)")
        else:
            lines.append(f"- t_abs span (trace-relative s): {a:.0f} .. {b:.0f} ({(b - a) / 3600:.1f} h)")
    else:
        lines.append("- t_abs: null (no shared clock)")
    lines.append(f"- kind counts: {df['kind'].value_counts().to_dict()}")
    lines.append(f"- in_tokens median/mean/p99: {df.in_tokens.median():.0f} / {df.in_tokens.mean():.0f} / "
                 f"{df.in_tokens.quantile(.99):.0f}; out_tokens median/mean: {df.out_tokens.median():.0f} / "
                 f"{df.out_tokens.mean():.0f}")
    rps = df.groupby("session_id").size()
    lines.append(f"- requests/session median/mean/max: {rps.median():.0f} / {rps.mean():.1f} / {rps.max()}")
    nulls = {c: df[c].isna().mean() for c in df.columns}
    nulls["hash_ids"] = hs.null_count / max(n, 1)
    allnull = sorted(c for c, v in nulls.items() if v == 1.0)
    part = {c: f"{v:.1%}" for c, v in nulls.items() if 0 < v < 1}
    lines.append(f"- all-null columns: {', '.join(allnull) or 'none'}")
    lines.append(f"- partially null: {part or 'none'}")
    if df["block_size"].notna().any():
        lines.append(f"- block_size: {sorted(df['block_size'].dropna().unique().tolist())}")
    return "\n".join(lines)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        print(f"### {nm}\n{summarize(nm)}\n")
