"""Combined Section 1 figure (report/figs/s1_main.pdf), drawn from the plot data
that cache.py and timing.py persist in experiments/s1/out/*.pkl.

Panels: (a) simulated hit vs. TTL (+ deployed hit), (b) deployed vs. idealized
hit by idle gap (TraceLab, Copilot-Azure), (c) intra-session gap CDF, split
tool vs. human for TraceLab / Copilot-Azure, (d) per-600 s inter-arrival CV
(full traces).  Fonts >= 8 pt at print size (figure is 6.5 in wide).
"""
from __future__ import annotations

import pickle

import numpy as np
from matplotlib.lines import Line2D

from .common import OUT_DIR, SOURCES, plt_setup, savefig, style

GAP_LABELS = ["<10s", "1m", "2m", "5m", "10m", "30m", "1h", ">1h"]


def make():
    pc, pt = OUT_DIR / "s1_plot_cache.pkl", OUT_DIR / "s1_plot_timing.pkl"
    if not (pc.exists() and pt.exists()):
        return None
    cache = pickle.loads(pc.read_bytes())
    timing = pickle.loads(pt.read_bytes())
    plt = plt_setup()
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.5))
    (a, b), (c, d) = axs

    for k, r in cache.items():
        x = list(r["ttl"]) + [3e5]
        y = list(r["ttl"].values()) + [r["inf"]]
        a.plot(x, y, marker="o", markersize=3, **style(k))
        if "reported" in r:
            a.plot([4.5e5], [r["reported"]], marker="*", markersize=9, color=style(k)["color"], ls="none")
    a.set_xscale("log"); a.set_ylim(0, 1.03)
    a.set_xticks([60, 300, 3600, 3e5]); a.set_xticklabels(["1m", "5m", "1h", r"$\infty$"])
    a.set_xlabel("cache TTL"); a.set_ylabel("token-weighted hit")
    a.set_title("(a) Simulated hit vs. TTL (★ deployed)")

    for k, r in cache.items():
        if r["gap"] is None or "reported" not in r["gap"]:
            continue
        col = style(k)["color"]
        b.plot(range(8), r["gap"]["reported"].values, marker="o", markersize=3, color=col, ls="-")
        b.plot(range(8), r["gap"]["sim_inf"].values, color=col, ls=":")
    b.axvspan(2.5, 4.5, color="#f3e1d6", zorder=0)
    # bins are upper edges: <10s, 10-60s, 1-2m, 2-5m, 5-10m, 10-30m, 30-60m, >1h
    b.set_xticks(range(8)); b.set_xticklabels(["<10s", "<1m", "<2m", "<5m", "<10m", "<30m", "<1h", ">1h"])
    b.tick_params(axis="x", labelrotation=40)
    b.set_ylim(0, 1.03); b.set_xlabel("idle gap before call (bin upper edge)")
    b.set_title("(b) Hit vs. idle gap")
    b.legend([Line2D([], [], color="#52514e", ls="-", marker="o", markersize=3),
              Line2D([], [], color="#52514e", ls=":")],
             ["deployed (reported)", "idealized (sim.)"], loc="lower left", frameon=False)

    for (k, cls), (x, y) in timing["gaps"].items():
        agent_split = SOURCES[k].role == "agentic" and (k, "tool") in timing["gaps"]
        if agent_split and cls == "all":
            continue
        if not agent_split and cls != "all":
            continue
        st = style(k)
        if agent_split:
            st["linestyle"] = "-" if cls == "tool" else ":"
        c.plot(x, y, **st)
    c.set_xscale("log"); c.set_xlim(1e-2, 1e6)
    c.axvline(10, color="#c3c2b7", lw=0.6, zorder=0); c.axvline(300, color="#c3c2b7", lw=0.6, zorder=0)
    c.set_xlabel("gap before call (s)"); c.set_ylabel("CDF")
    c.set_title("(c) Intra-session gaps")
    c.legend([Line2D([], [], color="#52514e", ls="-"), Line2D([], [], color="#52514e", ls=":")],
             ["agent: waits on tool", "agent: waits on human"], loc="upper left", frameon=False)

    for k, o in timing["burst"].items():
        if len(o["cv"]) > 2:
            x = np.sort(o["cv"]); y = np.arange(1, len(x) + 1) / len(x)
            d.plot(x, y, **style(k))
    d.axvline(1, color="#52514e", lw=0.6, ls=":")
    d.set_xlim(0, 4); d.set_xlabel("inter-arrival CV in a 600 s window"); d.set_ylabel("CDF")
    d.set_title("(d) Window CV (full traces)")

    fig.tight_layout(h_pad=1.0)
    h, l = [], []
    for ax in (a, d, c):
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l and not ll.startswith("_"):
                h.append(hh); l.append(ll)
    # source legend: one entry per source, keyed on colour/style
    keys = [k for k in SOURCES if any(k == kk for kk in list(cache) + list(timing["burst"])
                                      + [kk for kk, _ in timing["gaps"]])]
    hs = [Line2D([], [], **{kk: v for kk, v in style(k).items() if kk != "label"}) for k in keys]
    fig.legend(hs, [SOURCES[k].label for k in keys], loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.11))
    return savefig(fig, "s1_main")
