"""Merge the unit files that exist, say which are missing, write tables, figures and the notes.

    python -m experiments.sessions.decision.report [--quick]

Reads ``<out>/exp_a/<source>/split_*.parquet`` and ``<out>/exp_c/<part>/split_*.parquet``.
Writes ``<out>/tables/*.csv``, the figures (PNG at 200 dpi + PDF) to ``presentation/figs/``
(quick mode: ``<out>/figs/``) and ``DECISION_NOTES.md`` next to this file (quick mode:
``<out>/DECISION_NOTES.md``). Works on any subset of units; every table states its n.
"""
from __future__ import annotations

import argparse
import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import core  # noqa: E402
from . import exp_c  # noqa: E402
from .run_all import units  # noqa: E402

OTHERS = ["replay", "ours", "naive"]
FIGSIZE = (13.33, 7.5)          # 16:9 slide
plt.rcParams.update({"font.size": 17, "axes.titlesize": 19, "axes.labelsize": 17, "legend.fontsize": 15,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 200, "lines.linewidth": 2.6,
                     "pdf.fonttype": 42})


# ------------------------------------------------------------------------------ helpers
def md(t: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}

    def f(c, v):
        if c in fmt:
            return fmt[c](v)
        if isinstance(v, (float, np.floating)):
            return "-" if v != v else f"{v:.3g}"
        return str(v)
    head = "| " + " | ".join(str(c) for c in t.columns) + " |\n|" + "---|" * len(t.columns)
    body = ["| " + " | ".join(f(c, v) for c, v in zip(t.columns, r)) + " |" for r in t.itertuples(index=False)]
    return "\n".join([head, *body])


def pm(x, scale=1.0, digits=2) -> str:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "-"
    if len(x) == 1:
        return f"{scale * x[0]:.{digits}f}"
    return f"{scale * x.mean():.{digits}f} ± {scale * x.std(ddof=1):.{digits}f}"


def save(fig, cfg, name: str) -> str:
    cfg.figs.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.figs / f"{name}.png")
    fig.savefig(cfg.figs / f"{name}.pdf")
    plt.close(fig)
    return name


def expected(cfg) -> dict:
    exp = {}
    for u in units(cfg):
        key = ("exp_a/" + u[u.index("--source") + 1]) if "--source" in u else ("exp_c/" + u[u.index("--part") + 1])
        exp.setdefault(key, []).append(int(u[u.index("--split") + 1]))
    return exp


# ------------------------------------------------------------------------------ Experiment A
def load_a(cfg) -> dict:
    out = {}
    for source in core.SOURCES:
        df, have = core.read_units(cfg.out / "exp_a" / source)
        if df is not None:
            out[source] = df
    return out


def a_tables(A: dict) -> dict:
    """decisions (long), gaps (per split x workload x policy), stats."""
    dec, gaps, stats = [], [], []
    for source, df in A.items():
        for sp, g in df.groupby("split"):
            dec += [{**r, "source": source, "split": sp} for r in core.decisions(core.from_long(g))]
            tr = g[g["workload"] == "truth"].set_index(["policy", "x"])["hit"]
            for w in OTHERS:
                o = g[g["workload"] == w].set_index(["policy", "x"])["hit"]
                d = (o - tr).abs().dropna().reset_index()
                for pol, dd in d.groupby("policy"):
                    gaps.append({"source": source, "split": sp, "workload": w, "policy": pol,
                                 "max_gap": float(dd["hit"].max()), "mean_gap": float(dd["hit"].mean())})
            st = g.drop_duplicates("workload")
            stats += [{"source": source, "split": sp, "workload": r.workload, "sessions": r.sessions, "calls": r.calls,
                       "in_tokens": r.in_tokens, "engine": r.engine,
                       "hit_unbounded": float(g[(g.workload == r.workload) & (g.policy == "ttl") & ~np.isfinite(g.x)]["hit"].iloc[0])}
                      for r in st.itertuples()]
    return {"decisions": pd.DataFrame(dec), "gaps": pd.DataFrame(gaps), "stats": pd.DataFrame(stats)}


def fig_curves(cfg, A, policy: str, name: str, xlabel: str):
    srcs = [s for s in core.SOURCES if s in A and (A[s]["policy"] == policy).any()]
    if not srcs:
        return None
    fig, axes = plt.subplots(1, len(srcs), figsize=FIGSIZE, sharey=True, squeeze=False)
    for ax, source in zip(axes[0], srcs):
        g = A[source][A[source]["policy"] == policy]
        xs = np.array(sorted(g["x"].unique()))
        fin = xs[np.isfinite(xs)]
        xinf = fin.max() * 2.2
        pos = np.where(np.isfinite(xs), xs, xinf)
        for w in ["naive", "replay", "ours", "truth"]:
            p = g[g["workload"] == w].pivot_table(index="split", columns="x", values="hit").reindex(columns=xs)
            if p.empty:
                continue
            m, lo, hi = p.mean().to_numpy(), p.min().to_numpy(), p.max().to_numpy()
            k = len(fin)
            ax.fill_between(pos[:k], lo[:k], hi[:k], color=core.COLOR[w], alpha=0.13, lw=0)
            ax.plot(pos[:k], m[:k], color=core.COLOR[w], label=core.LABEL[w], zorder=3 if w == "truth" else 2,
                    ls="--" if w == "truth" else "-")
            if len(xs) > k:
                ax.errorbar([xinf], [m[k]], yerr=[[m[k] - lo[k]], [hi[k] - m[k]]], color=core.COLOR[w], marker="o", ms=8,
                            capsize=4, lw=1.5)
        ax.set_xscale("log")
        n = g["split"].nunique()
        ax.set_title(f"{core.SOURCES[source]} ({n} split{'s' if n != 1 else ''})")
        if policy == "ttl":
            ticks = [(30, "30s"), (60, "1m"), (300, "5m"), (900, "15m"), (3600, "1h"), (xinf, "∞")]
            ax.set_xticks([t for t, _ in ticks])
            ax.set_xticklabels([s for _, s in ticks])
            ax.minorticks_off()
        else:
            lo_x = fin[g.groupby("x")["hit"].max().reindex(fin).to_numpy() > 0.01]
            ax.set_xlim(fin.min() if len(lo_x) == 0 else lo_x.min() / 2, fin.max())
            ax.set_xticks([t for t in (1e5, 1e6, 1e7, 1e8, 1e9, 1e10) if fin.min() <= t <= fin.max()])
            ax.set_xticklabels([s for t, s in ((1e5, "100K"), (1e6, "1M"), (1e7, "10M"), (1e8, "100M"), (1e9, "1G"), (1e10, "10G"))
                                if fin.min() <= t <= fin.max()])
            ax.minorticks_off()
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color="#dddddd", lw=0.8)
    axes[0][0].set_ylabel("Token-weighted cache hit ratio")
    h, l = axes[0][0].get_legend_handles_labels()
    order = [l.index(core.LABEL[w]) for w in core.WORKLOADS if core.LABEL[w] in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, frameon=False)
    fig.supxlabel(xlabel, y=0.085, fontsize=17)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    return save(fig, cfg, name)


def a_split_metrics(dec: pd.DataFrame) -> pd.DataFrame:
    """Per source x split x workload: the three regrets the A2 figure shows."""
    rows = []
    for (source, sp, w), g in dec.groupby(["source", "split", "workload"]):
        a = g[(g.decision == "a_ttl_target") & (g.param == core.SLACK)]
        b = g[g.decision == "b_ttl_cost"]
        c = g[(g.decision == "c_capacity") & (g.param == core.SLACK)]
        rows.append({"source": source, "split": sp, "workload": w,
                     "a_shortfall": float(a["shortfall"].mean()), "a_abs_log2": float(a["log2_ratio"].abs().mean()),
                     "a_over_mem": float(a["over_mem"].mean()),
                     "b_regret": float(b["regret"].mean()), "b_regret_max": float(b["regret"].max()),
                     "b_abs_log2": float(b["log2_ratio"].abs().mean()), "b_same": float(b["same"].mean()),
                     "c_shortfall": float(c["shortfall"].mean()) if len(c) else np.nan,
                     "c_abs_log2": float(c["log2_ratio"].abs().mean()) if len(c) else np.nan})
    return pd.DataFrame(rows)


def fig_regret(cfg, sm: pd.DataFrame):
    if sm.empty:
        return None
    srcs = [s for s in core.SOURCES if s in set(sm["source"])]
    panels = [("a_shortfall", 100, "(a) TTL for a hit-ratio target\nshortfall on real workload (points)"),
              ("b_regret", 100, "(b) TTL minimising cost\nextra cost on real workload (%)"),
              ("c_abs_log2", 1, "(c) LRU capacity for a target\ncapacity off by (factors of 2)")]
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    for ax, (col, scale, title) in zip(axes, panels):
        for j, w in enumerate(OTHERS):
            means, sds = [], []
            for s in srcs:
                v = sm[(sm.source == s) & (sm.workload == w)][col].to_numpy(float) * scale
                v = v[~np.isnan(v)]
                means.append(v.mean() if len(v) else 0.0)
                sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
            x = np.arange(len(srcs)) + (j - 1) * 0.27
            ax.bar(x, means, 0.25, yerr=[np.minimum(sds, means), sds], color=core.COLOR[w], label=core.LABEL[w], capsize=3,
                   error_kw={"lw": 1.2, "ecolor": "#444444"})
        ax.set_xticks(np.arange(len(srcs)))
        ax.set_xticklabels([core.SOURCES[s].replace("-", "-\n") for s in srcs], fontsize=14)
        ax.set_title(title, fontsize=16)
        ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))
        ax.grid(axis="y", color="#dddddd", lw=0.8)
        ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, title="Setting chosen from:", title_fontsize=15)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    return save(fig, cfg, "A2_decision_regret")


# ------------------------------------------------------------------------------ Experiment C
def load_c(cfg) -> dict:
    out = {}
    for part in exp_c.PARTS:
        df, _ = core.read_units(cfg.out / "exp_c" / part)
        if df is not None:
            out[part] = df
    return out


def whatif_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["refused"].fillna("") == ""]
    rows = []
    for (kind, scen), g in df.groupby(["kind", "scenario"], sort=False):
        prop = g["prop"].iloc[0]
        r = {"workload": "AgentGen steered" if kind == "steered" else "real, gaps edited", "scenario": scen,
             "runs": len(g)}
        if prop in g and prop not in ("", "has_fanout"):
            r["realised property"] = float(g[prop].median())
        elif prop == "has_fanout":
            r["realised property"] = float(g["spawn_share"].mean())
        else:
            r["realised property"] = np.nan
        r.update({"hit unbounded": pm(g["hit_unbounded"], 100, 1), "hit @5m": pm(g["hit_300"], 100, 1),
                  "TTL (a) median": core.ttl_label(float(g["ttl_a"].median())),
                  "TTL (a) range": f"{core.ttl_label(g['ttl_a'].min())}..{core.ttl_label(g['ttl_a'].max())}",
                  "TTL (b) median": core.ttl_label(float(g["ttl_b"].median())),
                  "TTL (b) range": f"{core.ttl_label(g['ttl_b'].min())}..{core.ttl_label(g['ttl_b'].max())}"})
        if "cap_c" in g and g["cap_c"].notna().any():
            r["capacity (c) median"] = core.cap_label(float(g["cap_c"].median()))
        rows.append(r)
    return pd.DataFrame(rows)


def fig_whatif(cfg, df: pd.DataFrame):
    df = df[df["refused"].fillna("") == ""]
    base = df[(df.scenario == "base") & (df.kind == "steered")]
    if base.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    style = {"tool_wait_med_s": ("o", "-", "#1f6fd1"), "human_pause_med_s": ("s", "-", "#0b3d91"),
             "duration_s": ("^", "-", "#6aa9f0")}
    for ax, (col, ylab, log) in zip(axes, (("ttl_a", "Shortest TTL within 2 points of unbounded", True),
                                           ("hit_300", "Hit ratio at TTL = 5 min", False))):
        for prop, (mk, ls, colr) in style.items():
            for kind in ("steered", "edit"):
                g = pd.concat([df[(df.prop == prop) & (df.kind == kind)],
                               df[(df.scenario == "base") & (df.kind == kind)].assign(factor=1.0)])
                if (g["scenario"] != "base").sum() == 0:
                    continue
                v = g.assign(y=np.where(np.isinf(g[col]), 7200.0, g[col])).groupby("factor")["y"]
                m, lo, hi = v.median(), v.min(), v.max()
                c = colr if kind == "steered" else core.COLOR["replay"]
                ax.errorbar(m.index, m.values, yerr=[m.values - lo.values, hi.values - m.values], marker=mk, ms=9,
                            ls=ls if kind == "steered" else ":", color=c, capsize=3,
                            label=f"{exp_c.PROPS[prop]}" + ("" if kind == "steered" else " (real, gaps edited)"))
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 1, 2, 4])
        ax.set_xticklabels(["x0.5", "x1", "x2", "x4"])
        ax.set_xlabel("Property changed by")
        ax.set_title(ylab, fontsize=17)
        if log:
            ax.set_yscale("log")
            ax.set_yticks([60, 300, 900, 3600, 7200])
            ax.set_yticklabels(["1m", "5m", "15m", "1h", ">1h"])
            ax.minorticks_off()
        ax.grid(axis="y", color="#dddddd", lw=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=14)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return save(fig, cfg, "C1_whatif_tracelab")


def fig_whatif_weka(cfg, df: pd.DataFrame):
    df = df[df["refused"].fillna("") == ""]
    if df.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, (col, ylab, scale) in zip(axes, (("hit_300", "Hit ratio at TTL = 5 min", 1.0),
                                             ("cap_c", "LRU capacity within 2 points of unbounded (M tokens)", 1e-6))):
        ax.scatter(df["spawn_share"], df[col] * scale, color=core.COLOR["ours"], s=90, zorder=3)
        m = df.groupby("scenario", sort=False).agg(x=("spawn_share", "mean"), y=(col, "mean")).sort_values("x")
        ax.plot(m["x"], m["y"] * scale, color=core.COLOR["ours"], label=core.LABEL["ours"] + ", steered")
        ax.set_xlabel("Share of root sessions that spawn subagents")
        ax.set_title(ylab, fontsize=17)
        ax.grid(axis="y", color="#dddddd", lw=0.8)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    return save(fig, cfg, "C1b_whatif_weka_fanout")


def sanity_summary(df: pd.DataFrame) -> tuple:
    d = df[df["workload"] != "truth"]
    cases = d.pivot_table(index=["split", "prop", "group"], columns="workload",
                          values=["curve_gap", "curve_mae", "hit300_err", "a_shortfall", "b_regret", "a_abs_log2"])
    rows = []
    for (prop, grp), g in d.groupby(["prop", "group"], sort=False):
        r = {"property": exp_c.PROPS[prop], "group": grp, "splits": g["split"].nunique(),
             "target / train median": f"{g['target_median'].median():.3g} / {g['train_median'].median():.3g}"}
        for w in ("unsteered", "steered", "replay"):
            r[f"curve gap {w} (pts)"] = pm(g[g.workload == w]["curve_gap"], 100, 1)
        for w in ("unsteered", "steered"):
            r[f"(b) regret {w} (%)"] = pm(g[g.workload == w]["b_regret"], 100, 1)
        rows.append(r)
    return pd.DataFrame(rows), cases


def fig_sanity(cfg, df: pd.DataFrame):
    d = df[df["workload"] != "truth"]
    if d.empty or "steered" not in set(d["workload"]):
        return None
    groups = [(p, g) for p in exp_c.PROPS for g in ("low", "high") if ((d.prop == p) & (d.group == g)).any()]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    spec = [("replay", core.COLOR["replay"], core.LABEL["replay"] + " (all training sessions)"),
            ("unsteered", "#9cc4f2", core.LABEL["ours"] + ", unsteered"),
            ("steered", core.COLOR["ours"], core.LABEL["ours"] + ", steered to the group")]
    for j, (w, c, lab) in enumerate(spec):
        means, sds = [], []
        for p, g in groups:
            v = d[(d.prop == p) & (d.group == g) & (d.workload == w)]["curve_gap"].to_numpy(float) * 100
            means.append(v.mean() if len(v) else 0.0)
            sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        ax.bar(np.arange(len(groups)) + (j - 1) * 0.27, means, 0.25, yerr=[np.minimum(sds, means), sds], color=c, label=lab, capsize=3,
               error_kw={"lw": 1.2, "ecolor": "#444444"})
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{g}\n{exp_c.PROPS[p]}" for p, g in groups])
    ax.set_xlabel("Held-out developer group (split at the median of the property)")
    ax.set_ylabel("Max gap to the group's real\nhit-ratio-vs-TTL curve (points)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#dddddd", lw=0.8)
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=14)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save(fig, cfg, "C2_sanity_subpopulations")


# ------------------------------------------------------------------------------ notes
def _verdict(ours, replay, naive) -> str:
    """Rule used in the generated paragraphs: compare split means, tolerance = sd of replay over splits."""
    o, r, n = (np.asarray(v, float)[~np.isnan(np.asarray(v, float))] for v in (ours, replay, naive))
    if len(o) == 0 or len(r) == 0:
        return "no data"
    tol = r.std(ddof=1) if len(r) > 1 else 0.0
    if o.mean() < r.mean() - tol:
        s = "BETTER than replay"
    elif o.mean() <= r.mean() + tol:
        s = "indistinguishable from replay"
    else:
        s = "WORSE than replay"
    if len(n):
        s += (", better than request-level" if o.mean() < n.mean() else
              ", equal to request-level" if o.mean() == n.mean() else ", NOT better than request-level")
    if len(r) < 2:
        s += " [1 split: no spread, tolerance 0]"
    return s


def build(cfg) -> str:
    L = []
    add = L.append
    tdir = cfg.out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    cfg.figs.mkdir(parents=True, exist_ok=True)
    exp = expected(cfg)
    A, C = load_a(cfg), load_c(cfg)
    add("# Decision-level evaluation of the session generator")
    add("")
    add(f"Generated by `python -m experiments.sessions.decision.report{' --quick' if cfg.quick else ''}` on "
        f"{datetime.date.today().isoformat()}. Do not edit by hand: the setup text lives in `notes_static.md`, "
        "everything below 'Units' is recomputed from the unit files.")
    if cfg.quick:
        add("")
        add("> **QUICK MODE.** Tiny subsamples and coarse grids, meant to exercise the code. "
            "The numbers below are NOT results and must not be quoted.")
    static = core.HERE / "notes_static.md"
    if static.exists():
        add("")
        add(static.read_text(encoding="utf-8").strip())
    add("")
    add("## Configuration of this report")
    add("")
    add(f"- TTL grid (s): {', '.join(f'{v:g}' for v in cfg.ttls)}, plus unbounded. Fine grid for Experiment C: "
        f"{len(cfg.ttls_fine)} points, geometric, 30 s to 1 h.")
    add(f"- LRU capacity grid (tokens): {', '.join(core.cap_label(v) for v in cfg.caps_tok)}.")
    add(f"- Session start rates (Poisson, root sessions): {', '.join(cfg.rates)}.")
    add(f"- Decision (a)/(c) targets: within {', '.join(f'{100 * s:g}' for s in core.TARGETS)} points of the workload's own "
        f"unbounded hit ratio. Decision (b) prices (recomputed tokens per token-second held): "
        f"{', '.join(f'{p:g}' for p in core.PRICES)}.")
    add(f"- Root sessions per trace before splitting: " + ", ".join(
        f"{core.SOURCES[s]} {'all' if not n else n}" for s, n in cfg.max_roots.items()) + ".")
    add("")
    add("## Units")
    add("")
    rows = []
    for key, want in exp.items():
        df, have = core.read_units(cfg.out / key)
        miss = sorted(set(want) - set(have))
        u = df.drop_duplicates("split") if df is not None else None
        rows.append({"unit kind": key, "expected": len(want), "present": len(have),
                     "missing splits": ", ".join(map(str, miss)) or "none",
                     "seconds per unit (mean / max)": "-" if u is None else f"{u['unit_seconds'].mean():.0f} / {u['unit_seconds'].max():.0f}",
                     "peak RSS MB (max)": "-" if u is None else f"{u['unit_peak_rss_mb'].max():.0f}",
                     "kernel": "-" if u is None else ", ".join(sorted(set(u["kernel"])))})
    units_t = pd.DataFrame(rows)
    units_t.to_csv(tdir / "units.csv", index=False)
    add(md(units_t))
    n_missing = int((units_t["expected"] - units_t["present"]).sum())
    add("")
    add(f"{int(units_t['present'].sum())} of {int(units_t['expected'].sum())} units present"
        + (f"; **{n_missing} missing**: every number below is over the units present only." if n_missing else "."))
    val = cfg.out / "validate.csv"
    if val.exists():
        v = pd.read_csv(val)
        add("")
        add(f"Engine check (`validate.py`): {len(v)} comparisons with `agentgen.cachesim` and between the two engines "
            f"(kernels: {', '.join(sorted(set(v['kernel'])))}), largest absolute difference {v['abs_diff'].max():.1e}.")
    else:
        add("")
        add("Engine check (`validate.py`): not run in this output directory.")

    takeaways = []
    # ---------------------------------------------------------------- A
    add("")
    add("## Experiment A: decision agreement")
    sm = pd.DataFrame()
    if not A:
        add("")
        add("No Experiment A unit present.")
    else:
        T = a_tables(A)
        for k, t in T.items():
            t.to_csv(tdir / f"A_{k}.csv", index=False)
        dec, gaps, stats = T["decisions"], T["gaps"], T["stats"]
        sm = a_split_metrics(dec)
        sm.to_csv(tdir / "A_split_metrics.csv", index=False)
        add("")
        add("### Workloads (mean over splits)")
        add("")
        s = stats.groupby(["source", "workload"], sort=False).agg(
            splits=("split", "nunique"), sessions=("sessions", "mean"), calls=("calls", "mean"),
            tokens=("in_tokens", "mean"), unbounded=("hit_unbounded", "mean"), engine=("engine", "first")).reset_index()
        s["source"] = s["source"].map(core.SOURCES)
        s["workload"] = s["workload"].map(core.LABEL)
        add(md(s, {"sessions": lambda v: f"{v:.0f}", "calls": lambda v: f"{v:.0f}", "tokens": lambda v: f"{v:.3g}",
                   "unbounded": lambda v: f"{100 * v:.1f}%"}))
        add("")
        add("`sessions` counts child sessions too. The workloads have the same number of ROOT sessions, not the same "
            "number of calls or tokens.")
        add("")
        add("### Do the curves agree? Max absolute gap to the held-out real curve (hit-ratio points, mean ± sd over splits)")
        add("")
        rows = []
        for (source, pol), g in gaps.groupby(["source", "policy"], sort=False):
            r = {"trace": core.SOURCES[source], "curve": "hit vs TTL (incl. unbounded)" if pol == "ttl" else f"hit vs capacity, {pol[4:]}",
                 "splits": g["split"].nunique()}
            for w in OTHERS:
                r[core.LABEL[w]] = pm(g[g.workload == w]["max_gap"], 100, 1)
            r["ours vs replay"] = _verdict(g[g.workload == "ours"]["max_gap"], g[g.workload == "replay"]["max_gap"],
                                           g[g.workload == "naive"]["max_gap"])
            rows.append(r)
        add(md(pd.DataFrame(rows)))
        add("")
        add("### Decision (a): shortest TTL within 2 points of unbounded")
        add("")
        add("`chosen` = median over splits; `same` = share of splits with exactly the real workload's choice; "
            "`|log2|` = mean absolute log2 ratio to the real choice (1 = a factor of two; pairs with a '>1h' choice excluded); "
            "`shortfall` = points by which the real workload misses its own target at the chosen TTL; "
            "`memory` = TTL-cache memory on the real workload relative to its own choice.")
        add("")
        add(md(_decision_table(dec, "a_ttl_target", core.SLACK, core.ttl_label)))
        add("")
        add("### Decision (b): TTL minimising recompute + price x memory")
        add("")
        add("Regret = cost on the real workload at the chosen TTL over the real workload's minimum cost, minus 1; "
            "mean over the six prices per split, then mean ± sd over splits.")
        add("")
        rows = []
        for source in [s for s in core.SOURCES if s in set(sm["source"])]:
            for w in OTHERS:
                g = sm[(sm.source == source) & (sm.workload == w)]
                rows.append({"trace": core.SOURCES[source], "setting chosen from": core.LABEL[w], "splits": len(g),
                             "regret % (mean ± sd)": pm(g["b_regret"], 100, 1), "worst price, mean %": pm(g["b_regret_max"], 100, 1).split(" ±")[0],
                             "same TTL as real": f"{100 * g['b_same'].mean():.0f}%", "|log2| TTL ratio": pm(g["b_abs_log2"])})
        add(md(pd.DataFrame(rows)))
        add("")
        add("Chosen TTL per price (median over splits):")
        add("")
        b = dec[dec.decision == "b_ttl_cost"]
        rows = []
        for (source, price), g in b.groupby(["source", "param"], sort=False):
            r = {"trace": core.SOURCES[source], "price": f"{price:g}"}
            for w in core.WORKLOADS:
                r[core.LABEL[w]] = core.ttl_label(float(g[g.workload == w]["chosen"].median()))
            rows.append(r)
        add(md(pd.DataFrame(rows)))
        add("")
        add("### Decision (c): LRU capacity within 2 points of unbounded, per arrival rate")
        add("")
        add(md(_decision_table(dec, "c_capacity", core.SLACK, core.cap_label)))
        add("")
        add("The 5-point variants of (a) and (c) are in `tables/A_decisions.csv`.")
        f1 = fig_curves(cfg, A, "ttl", "A1_hit_vs_ttl", "Cache time-to-live")
        rate = list(cfg.rates)[-1]
        f1b = fig_curves(cfg, A, f"lru@{rate}", "A1b_hit_vs_capacity", f"LRU capacity (tokens), {rate} session starts")
        f2 = fig_regret(cfg, sm)
        g = gaps[gaps.policy == "ttl"].groupby("workload")["max_gap"].mean() * 100
        if f1:
            takeaways.append((f1, f"Over TTLs from 30 s to unbounded, the largest hit-ratio gap to held-out real sessions averages "
                                  f"{g.get('ours', np.nan):.1f} points for AgentGen, {g.get('replay', np.nan):.1f} for replayed real traces and "
                                  f"{g.get('naive', np.nan):.1f} for the request-level generator "
                                  f"(mean over {gaps['source'].nunique()} trace(s), {gaps.groupby('source')['split'].nunique().sum()} splits)."))
        g = gaps[gaps.policy == f"lru@{rate}"].groupby("workload")["max_gap"].mean() * 100
        if f1b:
            takeaways.append((f1b, f"Across LRU capacities at {rate} session starts, the largest hit-ratio gap to held-out real sessions averages "
                                   f"{g.get('ours', np.nan):.1f} points for AgentGen, {g.get('replay', np.nan):.1f} for replay and "
                                   f"{g.get('naive', np.nan):.1f} for the request-level generator."))
        if f2:
            m = sm.groupby("workload")[["a_shortfall", "b_regret", "c_abs_log2"]].mean() * 100
            takeaways.append((f2, "Using the setting each workload would choose on the real workload costs, for AgentGen / replay / request-level: "
                                  f"(a) {m.loc['ours', 'a_shortfall']:.1f} / {m.loc['replay', 'a_shortfall']:.1f} / {m.loc['naive', 'a_shortfall']:.1f} points of hit ratio, "
                                  f"(b) {m.loc['ours', 'b_regret']:.1f} / {m.loc['replay', 'b_regret']:.1f} / {m.loc['naive', 'b_regret']:.1f} % extra cost, "
                                  f"(c) a capacity off by {m.loc['ours', 'c_abs_log2'] / 100:.1f} / {m.loc['replay', 'c_abs_log2'] / 100:.1f} / {m.loc['naive', 'c_abs_log2'] / 100:.1f} factors of two "
                                  "(means over traces and splits; bars show the sd over splits)."))

    # ---------------------------------------------------------------- C
    add("")
    add("## Experiment C: what-if workloads by steering")
    san_stats = None
    if "whatif_tracelab" in C:
        w = C["whatif_tracelab"]
        t = whatif_table(w)
        t.to_csv(tdir / "C_whatif_tracelab.csv", index=False)
        add("")
        add(f"### TraceLab what-ifs ({w['split'].nunique()} split(s) x {w[w.kind == 'steered']['seed'].nunique()} seed(s), "
            f"{'n/a' if w.empty else int(w['calls'].notna().sum())} runs; TTL (a) = within 2 points of unbounded, "
            f"TTL (b) at price {core.PRICE_REF:g})")
        add("")
        add("`realised property` = median over generated sessions of the steered feature (seconds; share for compaction). "
            "'real, gaps edited' rows multiply the gaps inside held-out real sessions instead of steering.")
        add("")
        add(md(t))
        ref = w[w["refused"].fillna("") != ""]
        if len(ref):
            add("")
            add("Refused targets: " + "; ".join(f"{r.scenario} (split {r.split}): {r.refused}" for r in ref.itertuples()))
        f = fig_whatif(cfg, w)
        if f:
            ok = w[(w["refused"].fillna("") == "") & (w.kind == "steered")]
            med = ok.groupby("scenario", sort=False)["ttl_a"].median()
            h5 = ok.groupby("scenario", sort=False)["hit_300"].mean() * 100
            takeaways.append((f, "Steering one property at a time moves the TTL an operator would choose (decision a, median over runs): "
                                 + ", ".join(f"{k} {core.ttl_label(v)}" for k, v in med.items())
                                 + f"; hit ratio at a 5-minute TTL ranges from {h5.min():.1f}% ({h5.idxmin()}) to {h5.max():.1f}% ({h5.idxmax()})."))
    else:
        add("")
        add("No `whatif_tracelab` unit present.")
    if "whatif_weka" in C:
        w = C["whatif_weka"]
        t = whatif_table(w)
        t.to_csv(tdir / "C_whatif_weka.csv", index=False)
        add("")
        add(f"### Weka what-if: share of roots that spawn subagents ({w['split'].nunique()} split(s), native profile, "
            f"hash ids, LRU at {w['rate'].iloc[0]})")
        add("")
        add(md(t))
        ref = w[w["refused"].fillna("") != ""]
        if len(ref):
            add("")
            add("Refused targets: " + "; ".join(f"{r.scenario} (split {r.split}): {r.refused}" for r in ref.itertuples()))
        f = fig_whatif_weka(cfg, w)
        ok = w[w["refused"].fillna("") == ""]
        if f and len(ok):
            m = ok.groupby("scenario", sort=False).agg(x=("spawn_share", "mean"), h=("hit_300", "mean"), c=("cap_c", "median")).sort_values("x")
            takeaways.append((f, f"Moving the share of Weka roots that spawn subagents from {100 * m['x'].iloc[0]:.0f}% to {100 * m['x'].iloc[-1]:.0f}% "
                                 f"changes the hit ratio at a 5-minute TTL from {100 * m['h'].iloc[0]:.1f}% to {100 * m['h'].iloc[-1]:.1f}% and the LRU "
                                 f"capacity needed from {core.cap_label(m['c'].iloc[0])} to {core.cap_label(m['c'].iloc[-1])} tokens."))
    else:
        add("")
        add("No `whatif_weka` unit present.")
    if "sanity_tracelab" in C:
        sdf = C["sanity_tracelab"]
        t, cases = sanity_summary(sdf)
        t.to_csv(tdir / "C_sanity.csv", index=False)
        add("")
        add(f"### Sanity check against real subpopulations (TraceLab, {sdf['split'].nunique()} split(s))")
        add("")
        add("Held-out developers split at the median of a per-developer property; the generator never saw them. "
            "`curve gap` = max absolute gap to the group's real hit-ratio-vs-TTL curve (incl. unbounded).")
        add("")
        add(md(t))
        d = sdf[sdf.workload != "truth"]
        if "steered" in set(d["workload"]):
            p = d.pivot_table(index=["split", "prop", "group"], columns="workload", values="curve_gap").dropna(subset=["steered", "unsteered"])
            pb = d.pivot_table(index=["split", "prop", "group"], columns="workload", values="b_regret").dropna(subset=["steered", "unsteered"])
            wins = int((p["steered"] < p["unsteered"]).sum())
            san_stats = {"n": len(p), "wins": wins, "gap_s": 100 * p["steered"].mean(), "gap_u": 100 * p["unsteered"].mean(),
                         "gap_r": 100 * p["replay"].mean() if "replay" in p else np.nan,
                         "reg_s": 100 * pb["steered"].mean(), "reg_u": 100 * pb["unsteered"].mean(),
                         "wins_b": int((pb["steered"] < pb["unsteered"]).sum()), "ties_b": int((pb["steered"] == pb["unsteered"]).sum())}
            by = {exp_c.PROPS[k]: f"{int((g['steered'] < g['unsteered']).sum())}/{len(g)}" for k, g in p.groupby(level="prop")}
            add("")
            add(f"Steered closer to the real group than unsteered (curve gap) in **{wins} of {len(p)}** group x split cases "
                f"({', '.join(f'{k}: {v}' for k, v in by.items())}); mean curve gap {san_stats['gap_s']:.1f} points steered vs "
                f"{san_stats['gap_u']:.1f} unsteered ({san_stats['gap_r']:.1f} for replayed training sessions). Decision (b) regret: "
                f"{san_stats['reg_s']:.1f}% steered vs {san_stats['reg_u']:.1f}% unsteered (steered lower in {san_stats['wins_b']}, "
                f"equal in {san_stats['ties_b']} of {len(pb)}).")
            how = d[d.workload == "steered"]["how"].value_counts()
            add("")
            add("Targets used: " + ", ".join(f"{k} ({v})" for k, v in how.items()) + ". Cases without a steered workload were refused by the solver.")
            f = fig_sanity(cfg, sdf)
            if f:
                takeaways.append((f, f"Steering the generator to a held-out developer group's property brings its hit-ratio-vs-TTL curve "
                                     f"closer to that group's real curve in {wins} of {len(p)} cases (mean max gap {san_stats['gap_s']:.1f} "
                                     f"points steered vs {san_stats['gap_u']:.1f} unsteered)."))
    else:
        add("")
        add("No `sanity_tracelab` unit present.")

    # ---------------------------------------------------------------- figures and positions
    add("")
    add("## Figures and takeaways")
    add("")
    add(f"Directory: `{cfg.figs.relative_to(core.ROOT).as_posix() if cfg.figs.is_relative_to(core.ROOT) else cfg.figs.as_posix()}` "
        "(PNG at 200 dpi and PDF). Colours: Real (held-out) black, Real traces replayed grey, AgentGen (ours) blue, "
        "Request-level generator red. Lines are means over splits, bands and error bars the min-max range (A1) or sd (A2, C2) over splits.")
    add("")
    if takeaways:
        for name, text in takeaways:
            add(f"- **{name}**: {text}")
    else:
        add("No figure could be drawn from the units present.")
    add("")
    add("## The three positions")
    add("")
    add("Generated from the tables by fixed rules (ours vs replay: split means compared with a tolerance of one sd of replay "
        "over splits). Read them against the tables; with few units they are not conclusions.")
    add("")
    if sm.empty:
        add("No Experiment A unit present: nothing can be said yet.")
    else:
        per = []
        for source in [s for s in core.SOURCES if s in set(sm["source"])]:
            g = {w: sm[(sm.source == source) & (sm.workload == w)] for w in OTHERS}
            per.append((source, {c: _verdict(g["ours"][c], g["replay"][c], g["naive"][c]) for c in ("a_shortfall", "b_regret", "c_shortfall")},
                        {c: (100 * g["ours"][c].mean(), 100 * g["replay"][c].mean(), 100 * g["naive"][c].mean())
                         for c in ("a_shortfall", "b_regret", "c_shortfall")}))
        names = {"a_shortfall": "(a) shortfall, points", "b_regret": "(b) extra cost, %", "c_shortfall": "(c) shortfall, points"}
        add("Evidence by trace (AgentGen / replay / request-level):")
        add("")
        for source, v, num in per:
            add(f"- {core.SOURCES[source]}: " + "; ".join(f"{names[c]}: {num[c][0]:.1f} / {num[c][1]:.1f} / {num[c][2]:.1f} -> {v[c]}" for c in names))
        flat = [x for _, v, _ in per for x in v.values()]
        n_b, n_i, n_w = (sum(x.startswith(k) for x in flat) for k in ("BETTER", "indist", "WORSE"))
        add("")
        add(f"**(1) Better than real traces for some purpose.** In Experiment A the synthetic workload beats replayed real traces on "
            f"{n_b} of {len(flat)} trace x decision cells, so 'better at reproducing a held-out population's decisions' is "
            + ("not supported" if n_b <= len(flat) // 4 else "supported on some cells") + ". "
            "The purpose where it can do something replay cannot is the what-if of Experiment C: "
            + ("no sanity-check unit is present, so that claim is untested here." if san_stats is None else
               f"steering toward a held-out developer group's property moved the workload toward that group's real cache behaviour in "
               f"{san_stats['wins']} of {san_stats['n']} cases (curve gap {san_stats['gap_s']:.1f} vs {san_stats['gap_u']:.1f} points; "
               f"decision (b) regret {san_stats['reg_s']:.1f}% vs {san_stats['reg_u']:.1f}%). "
               + ("That supports using steered workloads for what-if questions on the checked properties."
                  if san_stats["wins"] >= 0.66 * san_stats["n"] and san_stats["gap_s"] < san_stats["gap_u"] else
                  "That does NOT show that a steered workload predicts a real shifted population better than the unsteered one; "
                  "the what-if curves are then sensitivity statements about the generator, not validated predictions.")))
        add(" What these experiments do not show: that a what-if along a property is causal (steering reweights donor sessions, so "
            "correlated properties move with the target), or anything about properties with no real subpopulation to check against.")
        add("")
        add(f"**(2) Good enough to enrich real traces.** AgentGen is indistinguishable from or better than replay on {n_i + n_b} of {len(flat)} "
            f"trace x decision cells and worse on {n_w}. "
            + ("Where it is indistinguishable, mixing synthetic sessions into a real trace would not change these three decisions, which is what "
               "enrichment needs; " if n_i + n_b else "")
            + ("the cells marked WORSE are where it would shift the decision." if n_w else "no cell is worse.")
            + " Not shown: decisions that depend on session start times or cross-session prefix sharing (out of scope here), and "
              "latency-level effects (no GPU run).")
        add("")
        nb = sum("NOT better than request-level" in x for x in flat)
        add(f"**(3) Not sufficient for most tasks.** The request-level generator is the reference for 'not sufficient': it leads to the "
            f"regrets in the last column above. AgentGen fails to beat it on {nb} of {len(flat)} cells and is worse than replay on {n_w}. "
            "Regret measures only UNDER-achievement on the real workload; over-provisioning shows in the `memory` and `|log2|` columns of the "
            "decision tables and must be read there. These experiments cover prefix-cache decisions in a simulator only.")
    return "\n".join(L) + "\n"


def _decision_table(dec, decision, slack, label) -> pd.DataFrame:
    d = dec[(dec.decision == decision) & (dec.param == slack)]
    rows = []
    for (source, rate), g in d.groupby(["source", "rate"], sort=False):
        for w in core.WORKLOADS:
            x = g[g.workload == w]
            r = {"trace": core.SOURCES[source]}
            if decision == "c_capacity":
                r["rate"] = rate
            r.update({"setting chosen from": core.LABEL[w], "splits": len(x), "chosen (median)": label(float(x["chosen"].median())),
                      "range": f"{label(x['chosen'].min())}..{label(x['chosen'].max())}",
                      "same": f"{100 * x['same'].mean():.0f}%", "|log2|": pm(x["log2_ratio"].abs()),
                      "shortfall pts (mean ± sd)": pm(x["shortfall"], 100, 1)})
            if decision == "a_ttl_target":
                r["memory vs real choice"] = pm(1 + x["over_mem"], 1, 2)
            rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    cfg = core.config(a.quick)
    text = build(cfg)
    cfg.notes.parent.mkdir(parents=True, exist_ok=True)
    cfg.notes.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {cfg.notes.as_posix()} ({len(text.splitlines())} lines); figures in {cfg.figs.as_posix()}")


if __name__ == "__main__":
    main()
