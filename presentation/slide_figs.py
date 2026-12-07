"""Figures drawn for the merged slide deck (simpler versions of the report figures).

Run from the repository root:  python presentation/slide_figs.py
Writes presentation/figs/slides/<name>.{png,pdf,csv}; each CSV holds exactly the plotted values.
matplotlib is used (not R) so these match the project's other figures, which all come from
the experiment report scripts in matplotlib.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "figs" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

# Project colour convention (HANDOFF.md): real black, resampled grey, AgentGen blue, request-level red.
COL = {"truth": "#000000", "replay": "#8c8c8c", "ours": "#1f6fd1", "naive": "#d62728"}
LAB = {"truth": "Held-out real sessions", "replay": "Resampled real sessions",
       "ours": "AgentGen", "naive": "Request-level generator"}

plt.rcParams.update({
    "figure.dpi": 200, "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.edgecolor": "#333333", "axes.linewidth": 0.8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name, data):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", dpi=500, bbox_inches="tight")
    data.to_csv(OUT / f"{name}.csv", index=False)
    plt.close(fig)
    print("wrote", OUT / name)


def cap_label(v):
    for div, s in ((1e9, "G"), (1e6, "M"), (1e3, "K")):
        if v >= div:
            return f"{v / div:g}{s}"
    return f"{v:g}"


# ---------------------------------------------------------------- capacity, Copilot-Azure, 1/min
def fig_capacity():
    files = sorted((ROOT / "experiments/sessions/decision/out/exp_a/copilot_azure_sample").glob("split_*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=["workload", "policy", "x", "hit", "split"]) for f in files])
    unb = (d[(d.policy == "ttl") & ~np.isfinite(d.x)].set_index(["split", "workload"])["hit"])
    c = d[d.policy == "lru@1/min"]
    agg = (c.groupby(["workload", "x"])["hit"].agg(mean="mean", lo="min", hi="max").reset_index())
    agg["splits"] = c["split"].nunique()

    # Decision (c) per split: smallest capacity within 2 points of the workload's own unbounded hit ratio.
    chosen = {}
    for w in ("truth", "ours"):
        caps = []
        for sp, g in c[c.workload == w].groupby("split"):
            target = unb[(sp, w)] - 0.02
            ok = g[g.hit >= target - 1e-12].sort_values("x")
            caps.append(ok.x.iloc[0])
        chosen[w] = float(np.median(caps))

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for w in ("naive", "replay", "ours", "truth"):
        g = agg[agg.workload == w].sort_values("x")
        g = g[g.x >= 3e4]
        ax.fill_between(g.x, g.lo, g.hi, color=COL[w], alpha=0.13, lw=0)
        ax.plot(g.x, g["mean"], color=COL[w], lw=2.4, ls="--" if w == "truth" else "-", label=LAB[w],
                zorder=3 if w == "truth" else 2)
    for w, ytxt in (("truth", 0.50), ("ours", 0.42)):
        ax.axvline(chosen[w], color=COL[w], lw=1.2, ls=":")
        ax.text(chosen[w] * 1.12, ytxt, cap_label(chosen[w]), color=COL[w], fontsize=14)
    ax.set_xscale("log")
    ax.set_xlim(3e4, 2e9)
    ax.set_ylim(0, 1)
    ax.set_xticks([1e5, 1e6, 1e7, 1e8, 1e9])
    ax.set_xticklabels(["100K", "1M", "10M", "100M", "1G"])
    ax.minorticks_off()
    ax.set_xlabel("LRU cache capacity (tokens, log)")
    ax.set_ylabel("Cache hit ratio (token-weighted)")
    ax.legend(loc="lower right", fontsize=13)
    data = agg.rename(columns={"mean": "hit_mean", "lo": "hit_min", "hi": "hit_max"})
    data["chosen_capacity_median"] = data.workload.map(chosen)
    save(fig, "S_capacity_copilot_1min", data)


# ---------------------------------------------------------------- small pools, Copilot-Azure
def fig_small_pool():
    a = pd.read_csv(ROOT / "experiments/sessions/enrich/out/agg_b1_copilot.csv")
    panels = [("joint_energy", "Session-shape error", "Energy distance", "linear"),
              ("hit_ttl5", "Cache hit-ratio error, 5-min TTL", "Absolute error (log)", "log")]
    styles = {"replay": dict(color=COL["replay"], ls="-", marker="o", label="Resampled real sessions"),
              "ours": dict(color=COL["ours"], ls="-", marker="o", label="AgentGen, h = 1.5 (default)"),
              "ours_h05": dict(color=COL["ours"], ls=":", marker="s", label="AgentGen, h = 0.5")}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    rows = []
    for ax, (metric, title, ylab, yscale) in zip(axes, panels):
        for m, st in styles.items():
            g = a[(a.metric == metric) & (a.method == m)].copy()
            g["n"] = g["n"].astype(float)
            g = g.sort_values("n")
            ax.fill_between(g.n, g.q25, g.q75, color=st["color"], alpha=0.12, lw=0)
            ax.plot(g.n, g["median"], lw=2.2, ms=5, **st)
            rows += [{"metric": metric, "method": m, "pool_n": r.n, "median": r["median"], "q25": r.q25,
                      "q75": r.q75, "pools": r.runs} for _, r in g.iterrows()]
        real = a[(a.metric == metric) & (a.method == "real")].iloc[0]
        ax.axhline(real["mean"], color="black", ls="--", lw=1.6, label="5,000 fresh real sessions")
        rows.append({"metric": metric, "method": "real_mean", "pool_n": np.nan, "median": real["mean"],
                     "q25": np.nan, "q75": np.nan, "pools": real.runs})
        ax.set_xscale("log")
        ax.set_yscale(yscale)
        if yscale == "linear":
            ax.set_ylim(0, None)
        ax.set_xticks([10, 100, 1000, 10000])
        ax.set_xticklabels(["10", "100", "1,000", "10,000"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Real sessions in the pool (log)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=13, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "S_small_pool_copilot", pd.DataFrame(rows))


if __name__ == "__main__":
    fig_capacity()
    fig_small_pool()


# ---------------------------------------------------------------- decision regret (A2, relabelled)
def fig_regret():
    sm = pd.read_csv(ROOT / "experiments/sessions/decision/out/tables/A_split_metrics.csv")
    srcs = [("tracelab", "TraceLab"), ("copilot_azure_sample", "Copilot-\nAzure"), ("weka_full", "Weka")]
    panels = [("a_shortfall", 100, "(a) TTL for a hit-ratio target", "Shortfall (points)"),
              ("b_regret", 100, "(b) TTL minimising cost", "Extra cost (%)"),
              ("c_abs_log2", 1, "(c) LRU capacity", "Error (factors of 2)")]
    ws = ["replay", "ours", "naive"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    rows = []
    for ax, (col, scale, title, ylab) in zip(axes, panels):
        for j, w in enumerate(ws):
            means, sds = [], []
            for s, _ in srcs:
                v = sm[(sm.source == s) & (sm.workload == w)][col].to_numpy(float) * scale
                v = v[~np.isnan(v)]
                means.append(v.mean())
                sds.append(v.std(ddof=1))
                rows.append({"panel": col, "source": s, "workload": w, "mean": v.mean(), "sd": v.std(ddof=1),
                             "splits": len(v)})
            x = np.arange(len(srcs)) + (j - 1) * 0.27
            ax.bar(x, means, 0.25, yerr=[np.minimum(sds, means), sds], color=COL[w], label=LAB[w], capsize=3,
                   error_kw={"lw": 1.1, "ecolor": "#444444"})
        ax.set_xticks(np.arange(len(srcs)))
        ax.set_xticklabels([l for _, l in srcs])
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=14, title="Setting chosen on:", title_fontsize=14,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "S_decision_regret", pd.DataFrame(rows))


# ---------------------------------------------------------------- coverage from a 100-session pool
def fig_coverage():
    b2 = ROOT / "experiments/sessions/enrich/out/b2"
    cov = pd.concat([pd.read_csv(f) for f in sorted(b2.glob("cover_*.csv"))])
    cov = cov[cov["N"].notna()]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    rows = []
    real = cov[cov.method == "real"].groupby("N")["cov_r50"].median().reset_index()
    ax.plot(real.N, real.cov_r50, color="black", ls="--", lw=2.2, label="N fresh real sessions")
    rows += [{"method": "real", "N": r.N, "median": r.cov_r50} for r in real.itertuples()]
    st = {"replay": dict(color=COL["replay"], ls="-", marker="o", label="Resampled real sessions"),
          "ours": dict(color=COL["ours"], ls="-", marker="o", label="AgentGen, h = 1.5 (default)"),
          "ours_h05": dict(color=COL["ours"], ls=":", marker="s", label="AgentGen, h = 0.5")}
    for m, s in st.items():
        g = (cov[(cov.method == m) & (cov.n == 100)].groupby("N")["cov_r50"]
             .agg(["median", "min", "max", "count"]).reset_index())
        ax.fill_between(g.N, g["min"], g["max"], color=s["color"], alpha=0.12, lw=0)
        ax.plot(g.N, g["median"], lw=2.2, ms=5, **s)
        rows += [{"method": m, "N": r.N, "median": r["median"], "min": r["min"], "max": r["max"],
                  "pools": r["count"]} for _, r in g.iterrows()]
    ax.set_xscale("log")
    ax.set_xticks([100, 1000, 10000])
    ax.set_xticklabels(["100", "1,000", "10,000"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0, 1)
    ax.set_xlabel("Workload size N (sessions, log)")
    ax.set_ylabel("Held-out sessions covered (share)")
    ax.legend(loc="upper left", fontsize=13)
    save(fig, "S_coverage_pool100", pd.DataFrame(rows))


if __name__ == "__main__":
    fig_regret()
    fig_coverage()
