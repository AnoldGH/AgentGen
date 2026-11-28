"""Experiments 1.1-1.3: lengths, session structure, context growth/dependency.

1.1  per-request input/output length CDFs and the in:out ratio.
1.2  LLM requests per session (and steps per turn where turn_idx exists).
1.3  context growth between consecutive requests of a session, and the lag-1
     correlation of (log) input length within sessions -- the quantity an
     i.i.d. request sampler sets to ~0 by construction.

Caveat carried into the text: Weka ``in`` is #blocks x 64 (block-rounded),
so Weka length rows over-state input tokens; prefer TraceLab for lengths.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (MAX_LENGTH_ROWS, ORDER, SOURCES, Results, ecdf, has, has_sessions, load,
                     no_data_panel, plt_setup, qs, savefig, style)

SESS_COLS = ["session_id", "req_idx", "turn_idx", "kind", "in_tokens", "new_tokens", "out_tokens"]


def _lengths(res: Results, data: dict[str, pd.DataFrame]):
    for k, df in data.items():
        if has(df, "in_tokens"):
            q = qs(df["in_tokens"])
            res.put("in_p50", k, q["p50"]); res.put("in_p90", k, q["p90"]); res.put("in_mean", k, q["mean"])
        if has(df, "out_tokens"):
            q = qs(df["out_tokens"])
            res.put("out_p50", k, q["p50"]); res.put("out_p90", k, q["p90"]); res.put("out_mean", k, q["mean"])
        if has(df, "in_tokens") and has(df, "out_tokens"):
            m = (df["out_tokens"] > 0) & df["in_tokens"].notna()
            r = df.loc[m, "in_tokens"] / df.loc[m, "out_tokens"]
            res.put("ratio_p50", k, qs(r)["p50"])
            res.put("ratio_agg", k, df["in_tokens"].sum() / max(1.0, df["out_tokens"].sum()))
        res.put("n_requests", k, len(df))


def _sessions(res: Results, data):
    for k, df in data.items():
        if not has_sessions(df):
            continue
        n = df.groupby("session_id").size()
        q = qs(n)
        res.put("req_per_sess_p50", k, q["p50"]); res.put("req_per_sess_p90", k, q["p90"])
        res.put("req_per_sess_mean", k, q["mean"]); res.put("n_sessions", k, len(n))
        res.put("frac_single_req_sess", k, float((n == 1).mean()))
        if has(df, "turn_idx"):
            spt = df.dropna(subset=["turn_idx"]).groupby(["session_id", "turn_idx"]).size()
            res.put("req_per_turn_p50", k, qs(spt)["p50"]); res.put("req_per_turn_mean", k, qs(spt)["mean"])
            tps = df.dropna(subset=["turn_idx"]).groupby("session_id")["turn_idx"].nunique()
            res.put("turns_per_sess_p50", k, qs(tps)["p50"]); res.put("turns_per_sess_mean", k, qs(tps)["mean"])


def consecutive_pairs(df: pd.DataFrame, col="in_tokens"):
    """(x_k, x_{k+1}) pairs within sessions (df already sorted by session, req_idx)."""
    d = df[["session_id", col]].dropna()
    same = d["session_id"].values[1:] == d["session_id"].values[:-1]
    x = d[col].values[:-1][same]
    y = d[col].values[1:][same]
    return x, y


def _growth(res: Results, data):
    out = {}
    for k, df in data.items():
        if not (has_sessions(df) and has(df, "in_tokens")):
            continue
        x, y = consecutive_pairs(df)
        if len(x) < 3:
            continue
        delta = y - x
        res.put("grow_frac", k, float((delta > 0).mean()))
        res.put("grow_delta_p50", k, float(np.median(delta)))
        res.put("grow_delta_pos_p50", k, float(np.median(delta[delta > 0])) if (delta > 0).any() else np.nan)
        res.put("shrink_frac", k, float((delta < 0).mean()))  # compaction / new context
        rel = delta[x > 0] / x[x > 0]
        res.put("grow_rel_p50", k, float(np.median(rel)))  # append size relative to current context
        lx, ly = np.log1p(x), np.log1p(y)
        res.put("lag1_r_log_in", k, float(np.corrcoef(lx, ly)[0, 1]) if lx.std() > 0 and ly.std() > 0 else np.nan)
        # within-session demeaned version (removes between-session level effect)
        d = df[["session_id", "in_tokens"]].dropna().copy()
        d["l"] = np.log1p(d["in_tokens"])
        d["l"] -= d.groupby("session_id")["l"].transform("mean")
        wx, wy = consecutive_pairs(d.rename(columns={"in_tokens": "_", "l": "in_tokens"}))
        if len(wx) > 2 and wx.std() > 0 and wy.std() > 0:
            res.put("lag1_r_within", k, float(np.corrcoef(wx, wy)[0, 1]))
        if has(df, "new_tokens"):
            m = df["in_tokens"] > 0
            res.put("new_share_p50", k, float((df.loc[m, "new_tokens"] / df.loc[m, "in_tokens"]).median()))
        out[k] = delta
    return out


def run(res: Results, data_dir=None):
    data = {}
    for k in ORDER:
        if SOURCES[k].sessions == "no":
            df = load(k, columns=["in_tokens", "out_tokens"], data_dir=data_dir, max_rows=MAX_LENGTH_ROWS)
        else:
            df = load(k, columns=SESS_COLS, data_dir=data_dir)
        if df is not None and len(df):
            data[k] = df
    _lengths(res, data)
    _sessions(res, data)
    deltas = _growth(res, data)
    plot(data, deltas)


def plot(data, deltas):
    plt = plt_setup()
    # ---- Fig 1.1: lengths
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.0))
    for ax, col, title in [(axs[0], "in_tokens", "Input tokens / request"),
                           (axs[1], "out_tokens", "Output tokens / request")]:
        drawn = False
        for k, df in data.items():
            if has(df, col):
                x, y = ecdf(df[col].clip(lower=1)); ax.plot(x, y, **style(k)); drawn = True
        ax.set_xscale("log"); ax.set_title(title); ax.set_ylabel("CDF")
        if not drawn:
            no_data_panel(ax)
    ax = axs[2]; drawn = False
    for k, df in data.items():
        if has(df, "in_tokens") and has(df, "out_tokens"):
            m = df["out_tokens"] > 0
            x, y = ecdf(df.loc[m, "in_tokens"].clip(lower=1) / df.loc[m, "out_tokens"]); ax.plot(x, y, **style(k)); drawn = True
    ax.set_xscale("log"); ax.set_title("Input : output ratio")
    if not drawn:
        no_data_panel(ax)
    _legend(fig, axs)
    savefig(fig, "s1_lengths")

    # ---- Fig 1.2/1.3: requests per session (CCDF) + context trajectory
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.0))
    ax = axs[0]; drawn = False
    for k, df in data.items():
        if has_sessions(df):
            n = df.groupby("session_id").size()
            x, y = ecdf(n); ax.plot(x, 1 - y + 1.0 / len(n), **style(k)); drawn = True
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title("Requests / session (CCDF)")
    if not drawn:
        no_data_panel(ax)
    ax = axs[1]; drawn = False
    for k, df in data.items():
        if not (has_sessions(df) and has(df, "in_tokens")):
            continue
        d = df[["session_id", "in_tokens"]].dropna().copy()
        d["pos"] = d.groupby("session_id").cumcount()
        d = d[d["pos"] < 60]
        med = d.groupby("pos")["in_tokens"].median()
        cnt = d.groupby("pos").size()
        med = med[cnt >= max(5, 0.02 * cnt.iloc[0])]
        if len(med) > 1:
            ax.plot(med.index + 1, med.values, **style(k)); drawn = True
    ax.set_yscale("log"); ax.set_title("Median input tokens at request $k$"); ax.set_xlabel("$k$ (position in session)")
    if not drawn:
        no_data_panel(ax)
    ax = axs[2]; drawn = False
    for k, dl in deltas.items():
        s = np.sign(dl) * np.log10(1 + np.abs(dl))
        x, y = ecdf(s); ax.plot(x, y, **style(k)); drawn = True
    ax.set_title(r"$\Delta$ input, request $k\to k{+}1$"); ax.set_ylabel("CDF")
    ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_xticklabels([r"$-10^4$", r"$-10^2$", "0", r"$10^2$", r"$10^4$"])
    if not drawn:
        no_data_panel(ax)
    _legend(fig, axs)
    savefig(fig, "s1_sessions")


def _legend(fig, axs):
    h, l = [], []
    for ax in np.atleast_1d(axs):
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    if h:
        fig.legend(h, l, loc="lower center", ncol=min(6, len(h)), frameon=False,
                   bbox_to_anchor=(0.5, -0.12 - 0.06 * ((len(h) - 1) // 6)))
    fig.tight_layout()
