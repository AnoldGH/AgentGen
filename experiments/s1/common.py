"""Shared helpers for Section 1 (agentic vs. chat workload characterization).

Everything here is read-only with respect to data: it loads
``data/processed/<source>.parquet`` files that follow the unified schema in
CONTRACT.md and never fabricates missing columns (a missing / all-null column
just makes the metric that needs it return NaN, which is rendered as "--").

Source registry
---------------
``SOURCES`` maps a canonical key to (candidate parquet stems, display label,
role).  Candidate stems are tried in order so that the script keeps working
whatever exact file name the core loader chose.  ``role`` is one of
``agentic`` / ``chat`` / ``code`` (non-agentic code completion, shown
separately).  ``PAIRS`` lists the same-provider pairs we lead with.
"""
from __future__ import annotations

import json
import logging
import math
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("AGENTGEN_DATA", ROOT / "data" / "processed"))
FIG_DIR = Path(os.environ.get("AGENTGEN_S1_FIGS", ROOT / "report" / "figs"))
TAB_DIR = Path(os.environ.get("AGENTGEN_S1_TABLES", ROOT / "report" / "tables"))
OUT_DIR = Path(os.environ.get("AGENTGEN_S1_OUT", ROOT / "experiments" / "s1" / "out"))

log = logging.getLogger("s1")

SCHEMA_COLS = [
    "source", "client_id", "session_id", "parent_session_id", "req_idx", "turn_idx",
    "kind", "t_abs", "t_rel", "in_tokens", "new_tokens", "cached_tokens_reported",
    "out_tokens", "hash_ids", "block_size", "gap_before_s", "tool_names",
    "tool_latency_s", "is_error",
]
# Columns loaded for everything except the cache simulation (hash_ids is heavy).
LIGHT_COLS = [c for c in SCHEMA_COLS if c not in ("hash_ids", "tool_names")]


@dataclass(frozen=True)
class Source:
    key: str
    stems: tuple[str, ...]
    label: str
    role: str            # agentic | chat | assist (coding-assistant API) | code (completion)
    sessions: str = "yes"  # yes | no | conv (only BurstGPT conversation-log rows have sessions)
    cache: str | None = None  # global (released hashes, shared clock) | session (released hashes)
                              # | synth (chains from token counts) | None (not measurable)
    full_stem: str | None = None  # full trace for arrival/skew metrics when `stems` is a sample


SOURCES: dict[str, Source] = {s.key: s for s in [
    # same-provider pairs first
    Source("bailian_chat", ("bailian_traceA", "bailian_chat"), "Bailian chat (traceA)", "chat", cache="global"),
    Source("bailian_coder", ("bailian_coder",), "Bailian coder", "assist", cache="global"),
    Source("mooncake_conv", ("mooncake_conversation",), "Mooncake conversation", "chat", sessions="no", cache="global"),
    Source("mooncake_tool", ("mooncake_toolagent",), "Mooncake toolagent", "agentic", sessions="no", cache="global"),
    # agentic with sessions
    Source("tracelab", ("tracelab",), "TraceLab", "agentic", cache="synth"),
    Source("weka", ("weka",), "Weka CC", "agentic", cache="session"),
    Source("copilot_azure", ("copilot_azure_sample",), "Copilot-Azure", "agentic", cache="synth",
           full_stem="copilot_azure"),
    # chat
    Source("azure_conv", ("azure2024_conv", "azure_conv_2024"), "Azure-conv 2024", "chat", sessions="no"),
    Source("burstgpt", ("burstgpt",), "BurstGPT", "chat", sessions="conv"),
    Source("servegen_conv", ("servegen_conv",), "ServeGen-conv", "chat"),
    # non-agentic code completion (context only)
    Source("azure_code", ("azure2024_code", "azure_code_2024"), "Azure-code 2024", "code", sessions="no"),
]}

PAIRS = [("bailian_chat", "bailian_coder", "Bailian (same provider)"),
         ("mooncake_conv", "mooncake_tool", "Mooncake (same cluster)")]

# Display order for tables: pairs first, then agentic, chat, code.
ORDER = ["bailian_chat", "bailian_coder", "mooncake_conv", "mooncake_tool",
         "tracelab", "weka", "copilot_azure", "azure_conv", "burstgpt",
         "servegen_conv", "azure_code"]
# Rows sampled (seeded) for per-request length statistics of huge traces.
MAX_LENGTH_ROWS = 2_000_000

# Categorical palette (reference palette, fixed order, assigned per entity so a
# missing source never repaints the others).  Role is encoded by line style
# (agentic solid, chat dashed, code dotted) so identity is never color-only.
_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
            "#008300", "#6250d6", "#e34948", "#52514e", "#8a6d3b", "#0f6f8f"]
COLOR = {k: _PALETTE[i % len(_PALETTE)] for i, k in enumerate(ORDER)}
LINESTYLE = {"agentic": "-", "chat": "--", "assist": "-.", "code": ":"}


def find_parquet(src: Source, data_dir: Path | None = None) -> Path | None:
    d = Path(data_dir or DATA_DIR)
    for stem in src.stems:
        p = d / f"{stem}.parquet"
        if p.exists():
            return p
        if (d / stem).is_dir():  # partitioned dataset directory
            return d / stem
    return None


def available(data_dir: Path | None = None) -> dict[str, Path]:
    out = {}
    for k in ORDER:
        p = find_parquet(SOURCES[k], data_dir)
        if p is not None:
            out[k] = p
    return out


_cache: dict[tuple, pd.DataFrame] = {}


def load(key: str, columns: Iterable[str] | None = None, data_dir: Path | None = None,
         max_rows: int | None = None, full: bool = False) -> pd.DataFrame | None:
    """Load a source with the requested schema columns (missing -> all-null).

    Returns None if the source parquet is absent.  Results are memoized per
    (key, columns) because several experiments reuse the light columns.
    """
    src = SOURCES[key]
    p = None
    if full and src.full_stem:
        p = find_parquet(Source(key, (src.full_stem,), src.label, src.role), data_dir)
    p = p or find_parquet(src, data_dir)
    if p is None:
        return None
    cols = tuple(columns or LIGHT_COLS)
    ck = (str(p), cols, max_rows)
    if ck in _cache:
        return _cache[ck]
    import pyarrow.parquet as pq
    present = set(pq.read_schema(p).names) if p.is_file() else None
    want = [c for c in cols if present is None or c in present]
    df = pd.read_parquet(p, columns=want)
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=0)
    if src.sessions == "conv" and "session_id" in df:
        # BurstGPT: only conversation-log rows carry real multi-request sessions
        conv = df["session_id"].astype("string").str.startswith("burstgpt:conv:").fillna(False)
        df["session_id"] = df["session_id"].where(conv.values, None)
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA if c not in ("hash_ids", "tool_names") else None
    df = normalize(df, sort=src.sessions != "no")
    _cache[ck] = df
    return df


def clear_cache():
    _cache.clear()


def normalize(df: pd.DataFrame, sort: bool = True) -> pd.DataFrame:
    """Coerce numeric columns and sort by session/request order."""
    for c in ("req_idx", "turn_idx", "t_abs", "t_rel", "in_tokens", "new_tokens",
              "cached_tokens_reported", "out_tokens", "block_size", "gap_before_s",
              "tool_latency_s"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    if not sort:
        return df
    sort = [c for c in ("session_id", "req_idx") if c in df.columns and df[c].notna().any()]
    if sort:
        df = df.sort_values(sort, kind="stable").reset_index(drop=True)
    return df


def has(df: pd.DataFrame | None, col: str) -> bool:
    return df is not None and col in df.columns and df[col].notna().any()


def has_sessions(df: pd.DataFrame | None, key: str | None = None) -> bool:
    """True if session_id groups more than one request for at least some sessions."""
    if key is not None and SOURCES[key].sessions == "no":
        return False
    if not has(df, "session_id"):
        return False
    vc = df["session_id"].value_counts()
    return bool((vc > 1).any())


def qs(x, q=(0.5, 0.9, 0.99)) -> dict:
    x = pd.Series(x).dropna().astype(float)
    if x.empty:
        return {f"p{int(round(v*100))}": math.nan for v in q} | {"mean": math.nan, "n": 0}
    out = {f"p{int(round(v*100))}": float(np.quantile(x, v)) for v in q}
    out["mean"] = float(x.mean())
    out["n"] = int(len(x))
    return out


def ecdf(x):
    x = np.sort(pd.Series(x).dropna().astype(float).values)
    if len(x) == 0:
        return x, x
    y = np.arange(1, len(x) + 1) / len(x)
    if len(x) > 4000:  # thin for PDF size; keep tails exact
        idx = np.unique(np.concatenate([np.linspace(0, len(x) - 1, 3000).astype(int),
                                        np.arange(max(0, len(x) - 200), len(x))]))
        x, y = x[idx], y[idx]
    return x, y


# ---------------------------------------------------------------- plotting
def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#52514e", "axes.linewidth": 0.6,
        "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.grid": True,
        "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    return plt


def style(key: str) -> dict:
    s = SOURCES[key]
    return dict(color=COLOR[key], linestyle=LINESTYLE[s.role], label=s.label)


def savefig(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / f"{name}.pdf"
    fig.savefig(p)
    import matplotlib.pyplot as plt
    plt.close(fig)
    log.info("wrote %s", p)
    return p


def no_data_panel(ax, msg="no data yet"):
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes,
            color="#8a8987", fontsize=7)


# ---------------------------------------------------------------- results
class Results:
    """Collects measured values: results[metric][source] = float."""

    def __init__(self):
        self.vals: dict[str, dict[str, float]] = {}
        self.notes: list[str] = []

    def put(self, metric: str, src: str, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = math.nan
        self.vals.setdefault(metric, {})[src] = v

    def get(self, metric, src, default=math.nan):
        return self.vals.get(metric, {}).get(src, default)

    def note(self, msg: str):
        log.warning(msg)
        self.notes.append(msg)

    def dump(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        clean = {m: {s: (None if (isinstance(v, float) and math.isnan(v)) else v)
                     for s, v in d.items()} for m, d in self.vals.items()}
        path.write_text(json.dumps({"values": clean, "notes": self.notes}, indent=1))


def guarded(name: str, fn: Callable, *a, res: Results | None = None, **kw):
    """Run one experiment; never let one failure kill make_all."""
    try:
        return fn(*a, **kw)
    except Exception as e:  # noqa: BLE001
        msg = f"[{name}] failed: {type(e).__name__}: {e}"
        if res is not None:
            res.note(msg)
        log.error("%s\n%s", msg, traceback.format_exc())
        return None
