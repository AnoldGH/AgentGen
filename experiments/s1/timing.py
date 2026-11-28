"""Experiments 1.5 (intra-session gap structure) and 1.6 (burstiness).

1.5  gap before each non-first request of a session, split by what the
     request is waiting on: ``tool`` (kind in {tool_result, subagent}) vs
     ``human`` (kind == user).  If gap_before_s is null we fall back to the
     start-to-start difference of t_rel/t_abs within the session and record a
     note (it then includes the previous request's service time).
1.6  arrival burstiness on the shared clock t_abs: index of dispersion of
     counts IDC(w) = Var/Mean of per-window counts for w in WINDOWS (Poisson
     = 1 at every scale), ServeGen-style per-600 s-window CV of inter-arrival
     times, and the active-session count over time (peak / mean).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (ORDER, SOURCES, Results, ecdf, has, has_sessions, load,
                     no_data_panel, plt_setup, qs, savefig, style)

WINDOWS = [1, 10, 60, 600, 3600]
TOOL_KINDS = {"tool_result", "subagent"}


def intra_gaps(df: pd.DataFrame, res: Results | None = None, key: str = "") -> pd.DataFrame:
    """Return DataFrame [gap, cls] for non-first requests of multi-request sessions."""
    first = df.groupby("session_id").cumcount() == 0
    if has(df, "gap_before_s"):
        gap = df["gap_before_s"]
        if res is not None:
            res.note(f"[1.5] {key}: gap = end-to-start idle (gap_before_s)")
            res.put("gap_end_to_start", key, 1)
    else:
        tcol = "t_rel" if has(df, "t_rel") else "t_abs"
        gap = df.groupby("session_id")[tcol].diff()
        if res is not None:
            res.note(f"[1.5] {key}: gap_before_s null; gap = start-to-start {tcol} diff")
            res.put("gap_end_to_start", key, 0)
    kind = df["kind"].astype("string").fillna("unknown") if "kind" in df else pd.Series("unknown", index=df.index)
    cls = np.where(kind.isin(list(TOOL_KINDS)), "tool", np.where(kind == "user", "human", "unknown"))
    if key in SOURCES and SOURCES[key].role == "chat":
        cls = np.where(cls == "unknown", "human", cls)  # every chat turn waits on a person
    out = pd.DataFrame({"gap": gap, "cls": cls})[~first.values]
    return out.dropna(subset=["gap"]).query("gap >= 0")


def _gaps(res: Results, data):
    out = {}
    for k, df in data.items():
        if not has_sessions(df, k) or not (has(df, "gap_before_s") or has(df, "t_rel") or has(df, "t_abs")):
            continue
        g = intra_gaps(df, res, k)
        if g.empty:
            continue
        out[k] = g
        q = qs(g["gap"])
        res.put("gap_p50", k, q["p50"]); res.put("gap_p90", k, q["p90"])
        res.put("gap_lt10s_frac", k, float((g["gap"] < 10).mean()))
        res.put("gap_gt300s_frac", k, float((g["gap"] > 300).mean()))
        for c in ("tool", "human"):
            s = g.loc[g["cls"] == c, "gap"]
            if len(s):
                qq = qs(s)
                res.put(f"gap_{c}_p50", k, qq["p50"]); res.put(f"gap_{c}_p90", k, qq["p90"])
                res.put(f"gap_{c}_frac", k, len(s) / len(g))
                res.put(f"gap_{c}_time_share", k, s.sum() / max(1e-9, g["gap"].sum()))
    return out


def idc(t: np.ndarray, w: float) -> float:
    t = np.sort(t[~np.isnan(t)])
    if len(t) < 10 or t[-1] - t[0] < 10 * w:
        return np.nan
    n = np.bincount(((t - t[0]) // w).astype(np.int64))
    return float(n.var() / n.mean()) if n.mean() > 0 else np.nan


def window_cvs(t: np.ndarray, w: float = 600, min_n: int = 10) -> np.ndarray:
    t = np.sort(t[~np.isnan(t)])
    if len(t) < min_n:
        return np.array([])
    b = ((t - t[0]) // w).astype(np.int64)
    cvs = []
    for _, idx in pd.Series(np.arange(len(t))).groupby(b):
        if len(idx) >= min_n:
            ia = np.diff(t[idx.values])
            if ia.mean() > 0:
                cvs.append(ia.std() / ia.mean())
    return np.array(cvs)


def _burst(res: Results, data):
    out = {}
    for k, df in data.items():
        if not has(df, "t_abs"):
            continue
        t = df["t_abs"].dropna().values.astype(float)
        if len(t) < 50:
            continue
        o = {"idc": {w: idc(t, w) for w in WINDOWS}, "cv": window_cvs(t)}
        for w, v in o["idc"].items():
            res.put(f"idc_{w}s", k, v)
        if len(o["cv"]):
            res.put("win600_cv_p50", k, float(np.median(o["cv"])))
        res.put("duration_h", k, (t.max() - t.min()) / 3600)
        res.put("mean_rate_rps", k, len(t) / max(1.0, t.max() - t.min()))
        if has_sessions(df):
            span = df.groupby("session_id")["t_abs"].agg(["min", "max"]).dropna()
            grid = np.arange(t.min(), t.max(), 60.0)
            if len(grid) > 1:
                starts = np.sort(span["min"].values); ends = np.sort(span["max"].values)
                act = np.searchsorted(starts, grid, side="right") - np.searchsorted(ends, grid, side="left")
                if act.mean() > 0:
                    res.put("active_sess_mean", k, float(act.mean()))
                    res.put("active_sess_peak_to_mean", k, float(act.max() / act.mean()))
                    # request intensity of an active session (req / min)
                    dur = (span["max"] - span["min"]).clip(lower=60)
                    n = df.groupby("session_id").size().reindex(span.index)
                    res.put("req_per_active_min_p50", k, float((n / (dur / 60)).median()))
        out[k] = o
    return out


COPILOT_WINDOW = (pd.Timestamp("2026-06-01", tz="UTC").timestamp(),
                  pd.Timestamp("2026-06-08", tz="UTC").timestamp())


def copilot_timestamp_check(res: Results, data_dir=None):
    """The Copilot-Azure release timestamp: start or end of a call?

    The core loader reads it as END (t_abs = timestamp - duration).  Under that
    reading the end-to-start gap is gap_before_s; under the START reading the
    gap would be (ts_{k+1}) - (ts_k + dur_k).  A correct reading yields almost
    no negative gaps (calls of one agent loop do not overlap)."""
    df = load("copilot_azure", columns=["session_id", "req_idx", "t_abs", "latency_s", "gap_before_s"],
              data_dir=data_dir)
    if df is None or not has(df, "latency_s"):
        return
    d = df.dropna(subset=["t_abs"]).copy()
    d["latency_s"] = pd.to_numeric(d["latency_s"], errors="coerce").fillna(0)
    raw = d["t_abs"] + d["latency_s"]  # the released timestamp
    same = d["session_id"].values[1:] == d["session_id"].values[:-1]
    g_end = (d["t_abs"].values[1:] - raw.values[:-1])[same]            # END reading
    g_start = (raw.values[1:] - (raw.values[:-1] + d["latency_s"].values[:-1]))[same]  # START reading
    res.put("copilot_neg_gap_end_reading", "copilot_azure", float((g_end < -1).mean()))
    res.put("copilot_neg_gap_start_reading", "copilot_azure", float((g_start < -1).mean()))


def run(res: Results, data_dir=None):
    copilot_timestamp_check(res, data_dir)
    gcols = ["session_id", "req_idx", "kind", "t_rel", "gap_before_s"]
    gdata = {}
    for k in ORDER:
        if SOURCES[k].sessions == "no":
            continue
        df = load(k, columns=gcols, data_dir=data_dir)
        if df is not None and len(df):
            gdata[k] = df
    gaps = _gaps(res, gdata)
    gdata.clear()
    bdata = {}
    for k in ORDER:
        df = load(k, columns=["session_id", "t_abs"], data_dir=data_dir, full=True)
        if df is None or not has(df, "t_abs"):
            continue
        if k == "copilot_azure":  # 0.1% rows with skewed client clocks fall outside the trace week
            df = df[(df["t_abs"] >= COPILOT_WINDOW[0]) & (df["t_abs"] < COPILOT_WINDOW[1])]
        bdata[k] = df
    burst = _burst(res, bdata)
    import pickle
    from .common import OUT_DIR
    curves = {}
    for k, g in gaps.items():
        curves[(k, "all")] = ecdf(g["gap"].clip(lower=1e-2))
        for c in ("tool", "human"):
            sel = g.loc[g["cls"] == c, "gap"]
            if len(sel) > 5:
                curves[(k, c)] = ecdf(sel.clip(lower=1e-2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "s1_plot_timing.pkl", "wb") as f:
        pickle.dump({"gaps": curves, "burst": burst}, f)
    plot(gaps, burst)


def plot(gaps, burst):
    plt = plt_setup()
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.1))
    ax = axs[0]; drawn = False
    for k, g in gaps.items():
        if SOURCES[k].role == "agentic" and (g["cls"] == "tool").any():
            for c, ls in (("tool", "-"), ("human", ":")):
                s = g.loc[g["cls"] == c, "gap"]
                if len(s) > 5:
                    x, y = ecdf(s.clip(lower=1e-2)); st = style(k); st["linestyle"] = ls
                    st["label"] = f"{SOURCES[k].label} ({c})"; ax.plot(x, y, **st); drawn = True
        else:
            x, y = ecdf(g["gap"].clip(lower=1e-2)); ax.plot(x, y, **style(k)); drawn = True
    ax.set_xscale("log"); ax.set_title("Gap before request (intra-session)"); ax.set_xlabel("seconds"); ax.set_ylabel("CDF")
    for t in (10, 300):
        ax.axvline(t, color="#c3c2b7", lw=0.5, zorder=0)
    if drawn:
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], color="#52514e", ls="-"), Line2D([], [], color="#52514e", ls=":")],
                  ["waits on tool", "waits on human"], fontsize=5.5, frameon=False, loc="upper left")
    else:
        no_data_panel(ax)
    ax = axs[1]; drawn = False
    for k, o in burst.items():
        xs = [w for w in WINDOWS if not np.isnan(o["idc"][w])]
        if xs:
            ax.plot(xs, [o["idc"][w] for w in xs], marker="o", markersize=2.5, **style(k)); drawn = True
    ax.axhline(1, color="#52514e", lw=0.6, ls=":"); ax.text(1, 1.1, "Poisson", fontsize=6, color="#52514e")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title("Index of dispersion of counts"); ax.set_xlabel("window (s)")
    if not drawn:
        no_data_panel(ax)
    ax = axs[2]; drawn = False
    for k, o in burst.items():
        if len(o["cv"]) > 2:
            x, y = ecdf(o["cv"]); ax.plot(x, y, **style(k)); drawn = True
    ax.axvline(1, color="#52514e", lw=0.6, ls=":")
    ax.set_xlim(0, 4)
    ax.set_title("Inter-arrival CV per 600 s window"); ax.set_ylabel("CDF")
    if not drawn:
        no_data_panel(ax)
    fig.tight_layout()
    h, l = [], []
    for a in axs[1:]:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll.endswith(("(tool)", "(human)")):
                continue
            if ll not in l:
                h.append(hh); l.append(ll)
    if h:
        fig.legend(h, l, loc="lower center", ncol=min(6, len(h)), frameon=False,
                   bbox_to_anchor=(0.66, -0.14 - 0.06 * ((len(h) - 1) // 4)))
    savefig(fig, "s1_timing")
