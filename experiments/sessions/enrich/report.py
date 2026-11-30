"""Merge whatever unit files exist into tables, figures and ENRICH_NOTES.md.

    python -m experiments.sessions.enrich.report [--quick]

Reads ``<out>/b1``, ``<out>/b2``, ``<out>/b3`` (any subset of the units; missing ones are listed),
writes ``<out>/tables.md``, ``<out>/agg_<source>.csv``, the figures
``presentation/figs/enrich_*.{png,pdf}`` and ``ENRICH_NOTES.md`` (quick mode: everything under
``<out>_quick``, so a smoke test never overwrites results). Needs no cache and no trace data.

Aggregation. One value per pool; a point of a curve is the MEDIAN over the pools of that size
(all developer splits together on TraceLab) and the band is the interquartile range. The "all"
pool is a single pool, so its spread is over workload seeds. Tail quantities are shown as
estimate / truth; their error is |log10(estimate / truth)|.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import common as C
from . import config as K
from . import notes_text, units

CURVES = [("joint_energy", "Session structure\n(energy distance)"), ("c_prompt", "Prompt length per call\n(W1, log10 tokens)"),
          ("hit_ttl5", "Cache hit ratio, 5-min TTL\n(absolute error)"), ("top5_share", "Top-5% session share\n(absolute error)")]
TAILS = [("p99_calls", "Calls per session"), ("p99_duration_s", "Session duration"),
         ("p99_max_prompt", "Peak prompt size"), ("p99_kv", "Cache footprint per session")]
DIST = ["joint_energy", "f_calls", "f_duration_s", "c_prompt", "c_new_tokens", "c_out_tokens", "top5_share"]
CACHE = ["hit_ttl1", "hit_ttl5", "hit_ttl10", "hit_ttl60", "hit_unbounded", "hit_by_pos", "hit_vs_gap", "kv_blocks_ttl5"]
TAILERR = [f"te_p{q}_{k}" for k in C.TAIL_COLS for q in C.TAIL_Q]
DS = ["ds_inflight_p99", "ds_cache_peak"]
GROUPS = {"distribution": DIST, "cache": CACHE, "tails": TAILERR}
KEY = ["source", "split", "n", "pool", "seed"]
FIG = {"dir": None, "made": []}
RULE = ("a metric is a win (W) for the first method when its median error over pools is below 0.8x the other's and it is better "
        "in at least 2/3 of the pools; a loss (L) when above 1.25x and better in at most 1/3; otherwise a tie (T). A group is "
        "'helps' / 'hurts' when wins / losses are at least half of its metrics and outnumber the other; otherwise 'neutral'.")


# ------------------------------------------------------------------------------------ data
def read_units(quick: bool, pattern: str) -> pd.DataFrame:
    files = sorted(K.out_dir(quick).glob(pattern))
    parts = []
    for f in files:
        try:
            parts.append(pd.read_csv(f))
        except Exception as e:                       # an unreadable file is reported, not fatal
            print(f"[report] cannot read {f}: {e!r}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def wide(long: pd.DataFrame) -> pd.DataFrame:
    """One row per (pool, seed, method) with a column per metric."""
    if long.empty:
        return long
    d = long[~long["method"].isin(["truth", "info", "unit"])]
    return d.pivot_table(index=KEY + ["method"], columns="metric", values="value").reset_index()


def add_truth(w: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Tail ratios (``tr_*``) and errors (``te_*``) against the truth rows of the units; downstream
    ratios against the mean over the ``real`` rows (N fresh real sessions) when there are any."""
    if w.empty:
        return w
    t = long[long["method"] == "truth"].groupby(["source", "split", "metric"])["value"].first().unstack()
    t = t.add_prefix("truth_").reset_index()
    w = w.merge(t, on=["source", "split"], how="left")
    for k in C.TAIL_COLS:
        for q in C.TAIL_Q:
            a, b = f"tv_p{q}_{k}", f"truth_tv_p{q}_{k}"
            if a in w and b in w:
                w[f"tr_p{q}_{k}"] = w[a] / w[b]
                with np.errstate(divide="ignore", invalid="ignore"):
                    w[f"te_p{q}_{k}"] = np.abs(np.log10(w[f"tr_p{q}_{k}"]))
        if f"tv_mean_{k}" in w and f"truth_tv_mean_{k}" in w:
            w[f"tr_mean_{k}"] = w[f"tv_mean_{k}"] / w[f"truth_tv_mean_{k}"]
    real = w[w["method"] == "real"]
    for k in DS:
        if k in w and len(real) and real[k].notna().any():
            w[f"tr_{k}"] = w[k] / float(real[k].mean())
            with np.errstate(divide="ignore", invalid="ignore"):
                w[f"te_{k}"] = np.abs(np.log10(w[f"tr_{k}"]))
    return w


def agg(w: pd.DataFrame, long: pd.DataFrame | None = None) -> pd.DataFrame:
    """Median / quartiles over pools per (n, method, metric); ``info`` and ``unit`` rows included."""
    rows = []
    if not w.empty:
        metrics = [c for c in w.columns if c not in KEY + ["method"] and not c.startswith("truth_")]
        for (n, m), g in w.groupby(["n", "method"]):
            for k in metrics:
                v = g[k].dropna().to_numpy(float)
                v = v[np.isfinite(v)]
                if len(v):
                    rows.append({"n": n, "method": m, "metric": k, "median": np.median(v), "q25": np.percentile(v, 25),
                                 "q75": np.percentile(v, 75), "mean": v.mean(), "min": v.min(), "max": v.max(), "runs": len(v)})
    if long is not None and not long.empty:
        for (n, m, k), g in long[long["method"].isin(["info", "unit"])].groupby(["n", "method", "metric"]):
            v = g["value"].dropna().to_numpy(float)
            if len(v):
                rows.append({"n": n, "method": m, "metric": k, "median": np.median(v), "q25": np.percentile(v, 25),
                             "q75": np.percentile(v, 75), "mean": v.mean(), "min": v.min(), "max": v.max(), "runs": len(v)})
    return pd.DataFrame(rows, columns=["n", "method", "metric", "median", "q25", "q75", "mean", "min", "max", "runs"])


def val(A: pd.DataFrame, metric: str, method: str, n, stat: str = "median") -> float:
    g = A[(A["metric"] == metric) & (A["method"] == method) & (A["n"] == n)]
    return float(g[stat].iloc[0]) if len(g) else float("nan")


def paired(w: pd.DataFrame, a: str, b: str, metrics: list) -> pd.DataFrame:
    """Per pool size and metric: median error of a and b, and the share of pools where a < b."""
    cols = ["n", "metric", a, b, "ratio", "wins", "pools"]
    if w.empty:
        return pd.DataFrame(columns=cols)
    A, B = w[w["method"] == a].set_index(KEY), w[w["method"] == b].set_index(KEY)
    idx = A.index.intersection(B.index)
    rows = []
    for n in sorted({i[2] for i in idx}):
        ii = [i for i in idx if i[2] == n]
        for k in metrics:
            if k not in A or k not in B:
                continue
            x, y = A.loc[ii, k].to_numpy(float), B.loc[ii, k].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.any():
                rows.append({"n": n, "metric": k, a: np.median(x[ok]), b: np.median(y[ok]),
                             "ratio": np.median(x[ok]) / max(np.median(y[ok]), 1e-12), "wins": float((x[ok] < y[ok]).mean()),
                             "pools": int(ok.sum())})
    return pd.DataFrame(rows, columns=cols)


def verdicts(P: pd.DataFrame) -> pd.DataFrame:
    """helps / neutral / hurts of the first method against the second, per pool size and metric
    group. A metric is a win (W) when the median error is below 0.8x the other's and the method is
    better in at least 2/3 of the pools; a loss (L) when above 1.25x and better in at most 1/3;
    else a tie (T). Group verdict: helps / hurts when wins / losses are at least half of the
    group's metrics and outnumber the other; else neutral."""
    rows = []
    for n, g in P.groupby("n"):
        rec = {"n": n, "pools": int(g["pools"].max())}
        for name, ms in GROUPS.items():
            h = g[g["metric"].isin(ms)]
            if h.empty:
                rec[name] = "-"
                continue
            win = int(((h["ratio"] < 0.8) & (h["wins"] >= 2 / 3)).sum())
            loss = int(((h["ratio"] > 1.25) & (h["wins"] <= 1 / 3)).sum())
            v = "helps" if win > loss and win >= len(h) / 2 else "hurts" if loss > win and loss >= len(h) / 2 else "neutral"
            rec[name] = f"{v} ({win}W/{len(h) - win - loss}T/{loss}L)"
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------- tables
def _f(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(v)
    if v is None or v != v:
        return "-"
    a = abs(v)
    return f"{v:.0f}" if a >= 1000 else f"{v:.1f}" if a >= 100 else f"{v:.2f}" if a >= 1 else f"{v:.3f}"


def md(t: pd.DataFrame, index: bool = True) -> str:
    if t is None or t.empty:
        return "_no data yet_"
    t = t.reset_index() if index else t
    out = ["| " + " | ".join(str(c) for c in t.columns) + " |", "|" + "---|" * len(t.columns)]
    for r in t.itertuples(index=False):
        out.append("| " + " | ".join(_f(v) for v in r) + " |")
    return "\n".join(out)


def _nidx(t: pd.DataFrame) -> pd.DataFrame:
    t.index = [int(i) if float(i).is_integer() else i for i in t.index]
    t.index.name = "n"
    return t


def table(A: pd.DataFrame, metric: str, methods, stat="median") -> pd.DataFrame:
    g = A[A["metric"] == metric]
    if g.empty:
        return pd.DataFrame()
    t = g.pivot(index="n", columns="method", values=stat)
    return _nidx(t[[m for m in methods if m in t]])


def multi(A: pd.DataFrame, metrics: list, method: str, stat="median") -> pd.DataFrame:
    g = A[A["metric"].isin(metrics) & (A["method"] == method)]
    if g.empty:
        return pd.DataFrame()
    t = g.pivot(index="n", columns="metric", values=stat)
    return _nidx(t[[m for m in metrics if m in t]])


# -------------------------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "legend.fontsize": 15, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "font.family": "DejaVu Sans", "figure.dpi": 100, "savefig.dpi": 200, "lines.linewidth": 2.4,
                         "lines.markersize": 7, "pdf.fonttype": 42})
    return plt


def _save(fig, name: str):
    d = FIG["dir"]
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    FIG["made"].append(name)


STYLE = {"ours_h05": ("ours", ":", "s", "AgentGen, bandwidth 0.5"), "mix50": ("mix", "--", "s", "Real + AgentGen, half and half")}


def _line(ax, A, metric, method, band=True):
    g = A[(A["metric"] == metric) & (A["method"] == method)].sort_values("n")
    g = g[g["median"] > 0]
    if g.empty:
        return
    key, ls, marker, label = STYLE.get(method, (method, "-", "o", C.LABELS.get(method, method)))
    c = C.COLORS[key]
    ax.plot(g["n"], g["median"], ls=ls, marker=marker, color=c, label=label, zorder=3)
    if band:
        ax.fill_between(g["n"], np.maximum(g["q25"], 1e-12), g["q75"], color=c, alpha=0.16, lw=0, zorder=2)


def _real_line(ax, A, metric):
    g = A[(A["metric"] == metric) & (A["method"] == "real")]
    if len(g) and g.iloc[0]["mean"] > 0:
        ax.axhline(g.iloc[0]["mean"], color=C.COLORS["real"], ls="--", lw=2, label=C.LABELS["real"], zorder=1)


def _ylim(ax, A, metric, methods):
    v = A[(A["metric"] == metric) & A["method"].isin(list(methods) + ["real"])]["median"].to_numpy(float)
    v = v[v > 0]
    if len(v):
        ax.set_ylim(v.min() / 2, v.max() * 2)


def _xaxis(ax, source, ns):
    ns = sorted(ns)
    ax.set_xscale("log")
    ax.set_xlabel(f"Real {K.UNIT[source]} in the pool")
    ticks = ns if len(ns) <= 6 else [t for t in (1, 10, 100, 1000, 10000) if ns[0] <= t <= ns[-1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(n):,}" for n in ticks])
    _no_minor(ax.xaxis)


def _no_minor(axis):
    from matplotlib.ticker import NullFormatter, NullLocator
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def _ratio_axis(ax, lo, hi):
    """Log axis of ratios with ticks like 0.5x, 1x, 2x."""
    lo, hi = max(lo, 1e-3), max(hi, lo * 1.01)
    cand = [2.0 ** k for k in range(-10, 40)]
    ticks = [t for t in cand if lo <= t <= hi]
    while len(ticks) > 7:
        ticks = [t for t in ticks[::2]] if 1.0 not in ticks[1::2] else ticks[1::2]
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks or [1.0])
    ax.set_yticklabels([f"{t:,.0f}x" if t >= 1 else f"{t:g}x" for t in (ticks or [1.0])])
    _no_minor(ax.yaxis)


def _legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="outside lower center", ncol=min(len(h), 4), frameon=False)


def fig_curves(A, source, name, methods):
    if A.empty or not A["method"].isin(methods).any():
        return
    plt = _style()
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.6), constrained_layout=True)
    ns = A[A["method"].isin(methods)]["n"].unique()
    for ax, (m, lab) in zip(axes, CURVES):
        for meth in methods:
            _line(ax, A, m, meth)
        _real_line(ax, A, m)
        ax.set_yscale("log")
        _ylim(ax, A, m, methods)
        ax.set_title(lab)
        _xaxis(ax, source, ns)
    axes[0].set_ylabel("Error against held-out sessions")
    _legend(fig, axes[0])
    _save(fig, name)
    plt.close(fig)


def fig_tails(A, source, name, methods):
    ms = [f"tr_{m}" for m, _ in TAILS]
    g = A[A["metric"].isin(ms) & A["method"].isin(methods)]
    if g.empty:
        return
    plt = _style()
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.6), constrained_layout=True, sharey=True)
    for ax, (m, lab) in zip(axes, TAILS):
        for meth in methods:
            _line(ax, A, f"tr_{m}", meth)
        ax.axhline(1.0, color=C.COLORS["real"], ls="--", lw=2, label=C.LABELS["real"], zorder=1)
        ax.set_yscale("log")
        ax.set_title(lab)
        _xaxis(ax, source, g["n"].unique())
    _ratio_axis(axes[0], min(0.25, float(g["median"].min()) * 0.7), max(4.0, float(g["median"].max()) * 1.4))
    axes[0].set_ylabel("99th percentile: estimate / truth")
    _legend(fig, axes[0])
    _save(fig, name)
    plt.close(fig)


def fig_coverage(cov: pd.DataFrame, name: str, ns, col="cov_r50"):
    real = cov[cov["method"] == "real"].sort_values("N")
    ns = [n for n in ns if ((cov["n"] == n) & cov["method"].isin(["replay", "ours"])).any()]
    if not ns:
        return
    plt = _style()
    fig, axes = plt.subplots(1, len(ns), figsize=(13.33, 5.8), constrained_layout=True, sharey=True, squeeze=False)
    for ax, n in zip(axes[0], ns):
        if len(real):
            ax.plot(real["N"], real[col], color=C.COLORS["real"], marker="o", label="Real (held-out): N fresh sessions")
        for m in ("replay", "ours"):
            g = cov[(cov["method"] == m) & (cov["n"] == n)].groupby("N")[col].agg(["median", "min", "max"]).reset_index()
            if g.empty:
                continue
            ax.plot(g["N"], g["median"], color=C.COLORS[m], marker="o", label=C.LABELS[m])
            ax.fill_between(g["N"], g["min"], g["max"], color=C.COLORS[m], alpha=0.16, lw=0)
        ax.set_xscale("log")
        Ns = sorted(cov["N"].unique())
        ax.set_xticks(Ns if len(Ns) <= 5 else Ns[::2])
        ax.set_xticklabels([f"{int(v):,}" for v in (Ns if len(Ns) <= 5 else Ns[::2])])
        _no_minor(ax.xaxis)
        ax.set_title(f"Pool of {int(n):,} real sessions")
        ax.set_xlabel("Workload size N (sessions)")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("Held-out sessions with a\nworkload session nearby")
    _legend(fig, axes[0][0])
    _save(fig, name)
    plt.close(fig)


def fig_downstream(dw: pd.DataFrame, real: pd.DataFrame, name: str, ns):
    """One dot per workload (pool x seed) of the estimate / value from N real held-out sessions."""
    ns = [n for n in ns if (dw["n"] == n).any()] if not dw.empty else []
    if not ns or real.empty:
        return
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.8), constrained_layout=True)
    labs = {"ds_cache_peak": "Peak cache memory", "ds_inflight_p99": "99th percentile of calls in flight"}
    rng = np.random.default_rng(0)
    for ax, k in zip(axes, ("ds_cache_peak", "ds_inflight_p99")):
        base = float(real[k].mean())
        allv = []
        groups = [("real", None)] + [(m, n) for n in ns for m in ("replay", "ours")]
        ticks = []
        for i, (m, n) in enumerate(groups):
            g = real if m == "real" else dw[(dw["method"] == m) & (dw["n"] == n)]
            v = g[k].dropna().to_numpy(float) / base
            allv += list(v[v > 0])
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=42, color=C.COLORS[m], alpha=0.75, zorder=3,
                       edgecolor="white", linewidth=0.6)
            if len(v):
                ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=C.COLORS[m], lw=3, zorder=4)
            ticks.append("Real\nheld-out" if m == "real" else f"{'Replay' if m == 'replay' else 'AgentGen'}\nn={int(n):,}")
        ax.axhline(1.0, color=C.COLORS["real"], ls="--", lw=1.5, zorder=1)
        ax.set_yscale("log")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(ticks)
        ax.set_title(labs[k])
        ax.grid(axis="x", visible=False)
        _ratio_axis(ax, min(0.5, min(allv) * 0.8), max(2.0, max(allv) * 1.25))
    axes[0].set_ylabel("Estimate / value from real sessions")
    _save(fig, name)
    plt.close(fig)


# ---------------------------------------------------------------------------------- sections
def nearest(ns, target):
    ns = sorted(ns)
    return min(ns, key=lambda n: abs(np.log(n) - np.log(target))) if ns else None


def section_b1(source: str, long: pd.DataFrame, suffix: str, out: list, take: list) -> None:
    long = long[long["source"] == source] if not long.empty else long
    out.append(f"## B1 on {source}: pools in {K.UNIT[source]}\n")
    if long.empty:
        out.append("_no B1 unit of this source yet_\n")
        return
    w = add_truth(wide(long), long)
    A = agg(w, long)
    A.to_csv(FIG["out"] / f"agg_b1_{source}.csv", index=False)
    meth = ["real", "replay", "ours", "ours_h05", "naive"]
    info = multi(A, ["pool_sessions", "diag_strata", "diag_nbr_median", "diag_donors_alone", "diag_pooled_new_tokens",
                     "diag_pooled_all_tool_wait", "diag_pooled_all_human_pause", "fit_failed", "t_fit"], "info")
    if not info.empty:
        info.insert(0, "pools", multi(A, ["pool_sessions"], "info", "runs")["pool_sessions"].astype(int))
        info.columns = [c.replace("diag_", "") for c in info.columns]
    out.append("### Pools and what the generator fell back to (medians over pools)\n\n" + md(info) + "\n")
    out.append("`strata`: NaN-pattern strata of the sampler; `nbr_median`: neighbours per donor (20 asked); `donors_alone`: "
               "share of donors without any neighbour (they are copied with ridge noise only); `pooled_*`: share of the call "
               "model's residual tables that had fewer than 200 values and were pooled with a parent stratum (`pooled_all_*`: "
               "with every stratum); `fit_failed`: share of pools on which `generate.fit` raised.\n")
    fl = long[long["metric"] == "FAILED"]
    if len(fl):
        t = fl.groupby(["n", "method"]).size().unstack(fill_value=0)
        out.append("**Workloads that could not be built (count of pool x seed)**\n\n" + md(_nidx(t)) + "\n")
        for note in fl["note"].dropna().unique()[:5]:
            out.append(f"- `{str(note)[:300]}`")
        out.append("")
    else:
        out.append("No workload failed to build.\n")
    for title, ms in (("Distribution metrics: median error over pools", DIST), ("Cache metrics: median error over pools", CACHE),
                      ("Tail quantities: median of estimate / truth (1 = exact)",
                       [f"tr_p{q}_{k}" for k in C.TAIL_COLS for q in C.TAIL_Q] + ["tr_mean_calls", "tr_mean_kv"]),
                      ("Downstream numbers: median of estimate / value from N real held-out sessions", [f"tr_{k}" for k in DS]),
                      ("Novelty against the pool and duplicates", ["novelty_median_ratio", "dup_dup_share", "dup_n_distinct"])):
        tabs = [(m, table(A, m, meth)) for m in ms]
        tabs = [(m, t) for m, t in tabs if not t.empty]
        if tabs:
            out.append(f"### {title}\n")
            for m, t in tabs:
                out.append(f"**{m}**\n\n" + md(t) + "\n")
    allm = DIST + CACHE + TAILERR
    V = {}
    for a in ("ours", "ours_h05"):
        P = paired(w, a, "replay", allm)
        if not P.empty:
            P.to_csv(FIG["out"] / f"paired_b1_{source}_{a}_vs_replay.csv", index=False)
            V[a] = verdicts(P)
            out.append(f"### Verdict per pool size: {a} against replay\n\n" + md(V[a], index=False) + "\n")
    if V:
        out.append("Rule: " + RULE + "\n")
    sfx = "" if source == "copilot" else "_tracelab"
    fig_curves(A, source, f"enrich_curves{sfx}", ("naive", "replay", "ours"))
    fig_tails(A, source, f"enrich_tails{sfx}", ("replay", "ours"))
    fig_curves(A, source, f"enrich_bandwidth{sfx}", ("replay", "ours", "ours_h05"))
    fig_tails(A, source, f"enrich_tails_bandwidth{sfx}", ("replay", "ours", "ours_h05"))
    # takeaways
    ns = sorted(A[A["method"] == "ours"]["n"].unique())
    if ns:
        n0 = nearest(ns, 100 if source == "copilot" else 2)
        n1 = ns[-1]
        u = K.UNIT[source]

        def trio(m, n):
            return (f"replay {_f(val(A, m, 'replay', n))}, AgentGen {_f(val(A, m, 'ours', n))}, "
                    f"request-level {_f(val(A, m, 'naive', n))}")
        take.append((f"enrich_curves{sfx}", f"Error against held-out sessions with a pool of {int(n0):,} {u}: session structure "
                     f"(energy distance) {trio('joint_energy', n0)}; cache hit ratio at a 5-min TTL {trio('hit_ttl5', n0)}. "
                     + (f"With {int(n1):,} {u}: structure {trio('joint_energy', n1)}." if n1 != n0 else "")))
        take.append((f"enrich_tails{sfx}", f"99th percentile of calls per session, estimate / truth, with a pool of {int(n0):,} {u}: "
                     f"replay {_f(val(A, 'tr_p99_calls', 'replay', n0))}x, AgentGen {_f(val(A, 'tr_p99_calls', 'ours', n0))}x; "
                     f"peak prompt size: replay {_f(val(A, 'tr_p99_max_prompt', 'replay', n0))}x, AgentGen "
                     f"{_f(val(A, 'tr_p99_max_prompt', 'ours', n0))}x (1x = the held-out value)."))
        take.append((f"enrich_bandwidth{sfx}", f"Sampling the same fitted generator with bandwidth 0.5 instead of 1.5, pool of "
                     f"{int(n0):,} {u}: structure error {_f(val(A, 'joint_energy', 'ours_h05', n0))} against "
                     f"{_f(val(A, 'joint_energy', 'ours', n0))} (replay {_f(val(A, 'joint_energy', 'replay', n0))}); 99th percentile of "
                     f"calls {_f(val(A, 'tr_p99_calls', 'ours_h05', n0))}x against {_f(val(A, 'tr_p99_calls', 'ours', n0))}x."))
        FIG.setdefault("verdict", {})[source] = V


def section_b2(cov: pd.DataFrame, down: pd.DataFrame, b1long: pd.DataFrame, cfg: dict, out: list, take: list) -> None:
    out.append("## B2: what repetition costs (Copilot-Azure)\n")
    out.append("### B2a: distinct sessions and exact duplicates in a workload of N sessions (median over pools)\n")
    if cov.empty or "N" not in cov or cov["N"].notna().sum() == 0:
        out.append("_no B2 cover unit yet_\n")
    else:
        if "note" in cov and cov["note"].notna().any():
            out.append("Units where the generator failed: " + "; ".join(f"n={r.n_label} pool={r.pool}: {str(r.note)[:200]}"
                                                                        for r in cov[cov["note"].notna()].itertuples()) + "\n")
        cov = cov[cov["N"].notna()].copy()
        cov["N"] = cov["N"].astype(int)
        cv = cov[cov["method"] != "real"]
        real = cov[cov["method"] == "real"].sort_values("N")
        for col, title in (("distinct", "distinct sessions"), ("dup_share", "share of exact duplicates")):
            t = cv.pivot_table(index="N", columns=["n", "method"], values=col, aggfunc="median")
            t.columns = [f"{m}({int(n)})" for n, m in t.columns]
            out.append(f"**{title}**\n\n" + md(t) + "\n")
        out.append(f"### B2b: coverage of the held-out population (radii r50 = {cov['radius_r50'].iloc[0]:.3f}, "
                   f"r25 = {cov['radius_r25'].iloc[0]:.3f}; median over pools)\n")
        for col in ("cov_r50", "cov_r25", "prec_r50", "prec_r25"):
            t = cv.pivot_table(index="N", columns=["n", "method"], values=col, aggfunc="median")
            t.columns = [f"{m}({int(n)})" for n, m in t.columns]
            if len(real):
                t.insert(0, "real", real.set_index("N")[col])
            out.append(f"**{col}**\n\n" + md(t) + "\n")
        eq = []
        if len(real) >= 2:
            for (n, m), g in cv.groupby(["n", "method"]):
                gm = g.groupby("N")["cov_r50"].median()
                for N in sorted({gm.index.min(), gm.index.max()}):
                    eq.append({"n": int(n), "method": m, "N": int(N), "coverage_r50": gm[N],
                               "equivalent_fresh_real_sessions": float(np.exp(np.interp(gm[N], real["cov_r50"], np.log(real["N"]))))})
            out.append("**Equivalent number of fresh real sessions** (same coverage at r50; clipped to the range of N measured "
                       "for real sessions)\n\n" + md(pd.DataFrame(eq), index=False) + "\n")
        ns = sorted(cv["n"].unique())
        pick = [n for n in (nearest(ns, 100), nearest(ns, 1000)) if n is not None]
        pick = sorted(set(pick))
        fig_coverage(cov, "enrich_coverage", pick)
        if pick:
            n0 = pick[0]
            g = cv[cv["n"] == n0]
            Ns = sorted(g["N"].unique())

            def c(m, N):
                v = g[(g["method"] == m) & (g["N"] == N)]["cov_r50"]
                return float(v.median()) if len(v) else float("nan")
            e = [r for r in eq if r["n"] == n0 and r["method"] == "ours" and r["N"] == Ns[-1]]
            take.append(("enrich_coverage", f"From a pool of {int(n0):,} real sessions, growing the workload from {Ns[0]:,} to {Ns[-1]:,} "
                         f"sessions moves the share of held-out sessions with a workload session nearby from {_f(c('replay', Ns[0]))} "
                         f"to {_f(c('replay', Ns[-1]))} for replay and from {_f(c('ours', Ns[0]))} to {_f(c('ours', Ns[-1]))} for AgentGen"
                         + (f" (as much as about {e[0]['equivalent_fresh_real_sessions']:,.0f} fresh real sessions)" if e else "")
                         + f"; precision at {Ns[-1]:,}: replay {_f(float(g[(g['method'] == 'replay') & (g['N'] == Ns[-1])]['prec_r50'].median()))}, "
                         f"AgentGen {_f(float(g[(g['method'] == 'ours') & (g['N'] == Ns[-1])]['prec_r50'].median()))}."))
    out.append("### B2c: a downstream estimate and its spread (fixed seeded Poisson start schedule)\n")
    real = wide(b1long[(b1long["source"] == "copilot") & (b1long["method"] == "real")]) if not b1long.empty else pd.DataFrame()
    if down.empty or real.empty or not all(k in real for k in DS):
        out.append("_needs B2 down units and B1 --ref units; not there yet_\n")
        return
    dw = wide(down)
    rows = []
    for k in DS:
        rv = real[k].dropna().to_numpy(float)
        rows.append({"quantity": k, "n": "-", "method": "real (N held-out)", "estimate / real": 1.0,
                     "spread between pools": float(rv.std(ddof=1) / rv.mean()) if len(rv) > 1 else np.nan,
                     "spread between seeds of a pool": np.nan, "workloads": len(rv)})
        for n in sorted(dw["n"].unique()):
            for m in ("replay", "ours", "ours_h05"):
                g = dw[(dw["n"] == n) & (dw["method"] == m)]
                g = g[g[k].notna()] if k in g else g.iloc[:0]
                if g.empty:
                    continue
                pm, ps = g.groupby("pool")[k].mean(), g.groupby("pool")[k].std(ddof=1)
                rows.append({"quantity": k, "n": int(n), "method": m, "estimate / real": float(pm.median() / rv.mean()),
                             "spread between pools": float(pm.std(ddof=1) / pm.mean()) if len(pm) > 1 else np.nan,
                             "spread between seeds of a pool": float((ps / pm).mean()) if ps.notna().any() else np.nan,
                             "workloads": len(g)})
    out.append(md(pd.DataFrame(rows), index=False) + "\n")
    out.append("`estimate / real`: median over pools of the pool's mean estimate, over the mean of the real workloads. Spreads are "
               "relative standard deviations: between pools (what owning only n sessions costs; for real: between draws of N "
               "sessions) and between workload seeds of one pool (what a user of one pool sees from run to run).\n")
    ns = sorted(dw["n"].unique())
    pick = sorted({ns[0], ns[-1]})
    fig_downstream(dw, real, "enrich_downstream", pick)
    r0 = [r for r in rows if r["n"] == int(pick[0])]

    def get(m, k, col):
        v = [r[col] for r in r0 if r["method"] == m and r["quantity"] == k]
        return v[0] if v else float("nan")
    take.append(("enrich_downstream", f"Peak cache memory estimated from a pool of {int(pick[0]):,} real sessions, relative to the value "
                 f"from real held-out sessions: replay {_f(get('replay', 'ds_cache_peak', 'estimate / real'))}x with a pool-to-pool "
                 f"spread of {_f(get('replay', 'ds_cache_peak', 'spread between pools'))}, AgentGen "
                 f"{_f(get('ours', 'ds_cache_peak', 'estimate / real'))}x with {_f(get('ours', 'ds_cache_peak', 'spread between pools'))}; "
                 f"run-to-run spread inside one pool: {_f(get('replay', 'ds_cache_peak', 'spread between seeds of a pool'))} and "
                 f"{_f(get('ours', 'ds_cache_peak', 'spread between seeds of a pool'))}."))


def section_b3(source: str, long: pd.DataFrame, out: list, take: list) -> None:
    long = long[long["source"] == source] if not long.empty else long
    out.append(f"## B3 on {source}: mixing real and generated sessions\n")
    if long.empty:
        out.append("_no B3 unit of this source yet_\n")
        return
    w = add_truth(wide(long), long)
    A = agg(w, long)
    A.to_csv(FIG["out"] / f"agg_b3_{source}.csv", index=False)
    meth = ["replay", "mix", "mix50", "ours"]
    share = multi(A, ["pool_sessions", "generated_share_mix"], "info")
    out.append("Pool sizes and the share of generated sessions in `mix`:\n\n" + md(share) + "\n")
    for m in ["joint_energy", "c_prompt", "top5_share", "hit_ttl5", "hit_by_pos", "kv_blocks_ttl5", "te_p99_calls", "te_p99_max_prompt",
              "te_p99_kv", "dup_dup_share"]:
        t = table(A, m, meth)
        if not t.empty:
            out.append(f"**{m}** (median over pools)\n\n" + md(t) + "\n")
    allm = DIST + CACHE + TAILERR
    for mix in ("mix", "mix50"):
        Pr, Po = paired(w, mix, "replay", allm), paired(w, mix, "ours", allm)
        if Pr.empty or Po.empty:
            continue
        t = Pr.merge(Po, on=["n", "metric"], suffixes=("_r", "_o"))
        t["better"] = np.minimum(t["replay"], t["ours"])
        t["ratio_to_better"] = t[f"{mix}_r"] / t["better"].clip(lower=1e-12)
        b3 = t.groupby("n").agg(metrics=("metric", "size"), within_10pct_of_better=("ratio_to_better", lambda s: int((s <= 1.1).sum())),
                                beats_both=("ratio_to_better", lambda s: int((s < 1.0).sum())),
                                median_ratio_to_better=("ratio_to_better", "median"))
        out.append(f"**Is `{mix}` at least as good as the better of replay and generated-only?** (per pool size, over "
                   f"{len(allm)} metrics; ratio = median error of {mix} / the smaller of the two medians)\n\n" + md(_nidx(b3)) + "\n")
        V = verdicts(Pr)
        out.append(f"**Verdict per pool size: {mix} against replay**\n\n" + md(V, index=False) + "\n")
        if mix == "mix":
            FIG.setdefault("b3", {})[source] = b3
    sfx = "" if source == "copilot" else "_tracelab"
    fig_curves(A, source, f"enrich_mix{sfx}", ("replay", "ours", "mix", "mix50"))
    ns = sorted(A[A["method"] == "mix"]["n"].unique())
    if ns:
        n0 = nearest(ns, 100 if source == "copilot" else 2)
        take.append((f"enrich_mix{sfx}", f"Pool of {int(n0):,} {K.UNIT[source]}, session-structure error: replay "
                     f"{_f(val(A, 'joint_energy', 'replay', n0))}, real + AgentGen {_f(val(A, 'joint_energy', 'mix', n0))}, half and half "
                     f"{_f(val(A, 'joint_energy', 'mix50', n0))}, AgentGen only {_f(val(A, 'joint_energy', 'ours', n0))}; share of exact "
                     f"duplicates: {_f(val(A, 'dup_dup_share', 'replay', n0))}, {_f(val(A, 'dup_dup_share', 'mix', n0))}, "
                     f"{_f(val(A, 'dup_dup_share', 'mix50', n0))}, {_f(val(A, 'dup_dup_share', 'ours', n0))}."))


def section_resources(longs: dict, cov: pd.DataFrame, out: list) -> None:
    rows = []
    for exp, d in longs.items():
        if d.empty:
            continue
        u = d[d["method"] == "unit"].pivot_table(index=["source", "n", "pool", "split"], columns="metric", values="value").reset_index()
        for (src, n), g in u.groupby(["source", "n"]):
            rows.append({"experiment": exp, "source": src, "n": int(n), "units": len(g), "wall_s_median": g["t_unit_s"].median(),
                         "wall_s_max": g["t_unit_s"].max(), "peak_rss_mb_max": g["peak_rss_mb"].max()})
    if not cov.empty and "t_unit_s" in cov:
        for n, g in cov.drop_duplicates(["n", "pool", "method"]).groupby("n"):
            rows.append({"experiment": "b2-cover", "source": "copilot", "n": int(n), "units": g["pool"].nunique(),
                         "wall_s_median": g["t_unit_s"].median(), "wall_s_max": g["t_unit_s"].max(), "peak_rss_mb_max": g["peak_rss_mb"].max()})
    out.append("## Measured cost of the units that exist (wall seconds, peak resident memory)\n\n"
               + md(pd.DataFrame(rows), index=False) + "\n")
    out.append("n = pool size (sessions or developers; the B1 `--ref` units appear under n = N; b2-cover `--ref` under n = 0). "
               "Peak memory is NaN where the platform gives no cheap reading.\n")


# ------------------------------------------------------------------------------------ main
def run(quick: bool = False, log=print) -> None:
    cfg = K.get(quick)
    FIG.update({"dir": K.fig_dir(quick), "out": K.out_dir(quick), "made": [], "verdict": {}, "b3": {}})
    K.out_dir(quick).mkdir(parents=True, exist_ok=True)
    us = units.main_units(quick)
    missing = [u for u in us if not u["path"].exists()]
    b1long, b3long = read_units(quick, "b1/*/*.csv"), read_units(quick, "b3/*/*.csv")
    cov, down = read_units(quick, "b2/cover_*.csv"), read_units(quick, "b2/down_*.csv")
    out, take = [], []
    for src in K.SOURCES:
        section_b1(src, b1long, "", out, take)
    section_b2(cov, down, b1long, cfg, out, take)
    for src in K.SOURCES:
        section_b3(src, b3long, out, take)
    section_resources({"b1": b1long, "b2-down": down, "b3": b3long}, cov, out)
    tables = "\n".join(out)
    (K.out_dir(quick) / "tables.md").write_text(tables, encoding="utf-8")
    text = notes_text.build(cfg, quick, us, missing, tables, take, FIG["made"], FIG["verdict"], FIG["b3"])
    K.notes_path(quick).write_text(text, encoding="utf-8")
    log(f"[report] {len(us) - len(missing)} of {len(us)} units present; {len(FIG['made'])} figures in {FIG['dir']}")
    log(f"[report] wrote {K.notes_path(quick)} and {K.out_dir(quick) / 'tables.md'}")
    if missing:
        log(f"[report] {len(missing)} units missing, e.g. `{missing[0]['cmd']}` (all: python -m experiments.sessions.enrich.units "
            f"--missing{' --quick' if quick else ''})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    run(a.quick)


if __name__ == "__main__":
    main()
