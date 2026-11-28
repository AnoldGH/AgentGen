"""Experiment 1.8: load skew across sessions and clients.

Top-k% share of requests and of input tokens, Gini coefficient, and Lorenz
curves.  Sessions require multi-request session_id; clients require
client_id (user for TraceLab, API key / user for chat traces when given).
"""
from __future__ import annotations

import numpy as np

from .common import ORDER, SOURCES, Results, has, has_sessions, load, no_data_panel, plt_setup, savefig, style


def top_share(v: np.ndarray, frac: float) -> float:
    v = np.sort(np.asarray(v, dtype=float))[::-1]
    if len(v) == 0 or v.sum() == 0:
        return np.nan
    k = max(1, int(np.ceil(frac * len(v))))
    return float(v[:k].sum() / v.sum())


def gini(v) -> float:
    v = np.sort(np.asarray(v, dtype=float))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))


def lorenz(v):
    v = np.sort(np.asarray(v, dtype=float))[::-1]
    c = np.concatenate([[0], np.cumsum(v) / v.sum()])
    x = np.linspace(0, 1, len(c))
    return x, c


def run(res: Results, data_dir=None):
    curves = {}
    for k in ORDER:
        if SOURCES[k].sessions == "no":  # one request per session and no client ids: nothing to measure
            continue
        df = load(k, columns=["session_id", "client_id", "in_tokens"], data_dir=data_dir, full=True)
        if df is None or not len(df):
            continue
        for unit, col, ok in (("sess", "session_id", has_sessions(df, k)),
                              ("client", "client_id", has(df, "client_id") and df["client_id"].nunique() > 1)):
            if not ok:
                continue
            n = df.groupby(col).size().values
            res.put(f"{unit}_top1_req_share", k, top_share(n, 0.01))
            res.put(f"{unit}_top5_req_share", k, top_share(n, 0.05))
            res.put(f"{unit}_gini_req", k, gini(n))
            if has(df, "in_tokens"):
                tok = df.groupby(col)["in_tokens"].sum().values
                res.put(f"{unit}_top5_tok_share", k, top_share(tok, 0.05))
            curves.setdefault(unit, {})[k] = lorenz(n)
            res.put(f"n_{unit}s", k, len(n))
    plot(curves)


def plot(curves):
    plt = plt_setup()
    fig, axs = plt.subplots(1, 2, figsize=(4.4, 2.0))
    for ax, unit, title in ((axs[0], "sess", "Sessions"), (axs[1], "client", "Clients / users")):
        cs = curves.get(unit, {})
        for k, (x, y) in cs.items():
            idx = np.unique(np.linspace(0, len(x) - 1, min(len(x), 2000)).astype(int))
            ax.plot(x[idx], y[idx], **style(k))
        ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=0.6)
        ax.axvline(0.05, color="#c3c2b7", lw=0.5, ls=":")
        ax.set_title(f"{title}: share of requests"); ax.set_xlabel("top fraction")
        if not cs:
            no_data_panel(ax)
    fig.tight_layout()
    h, l = [], []
    for a in axs:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    if h:
        fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    savefig(fig, "s1_skew")
