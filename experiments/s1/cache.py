"""Experiments 1.4 (prefix-cache reuse) and 1.7 (token / cost composition).

Uses the core block-level simulator ``agentgen.cachesim`` (validated against
TraceLab's published TTL sweep in data/processed/CACHESIM_VALIDATION.md).

Per source, by ``Source.cache``:
  global  -- released content hashes with a shared clock (Bailian, Mooncake):
             one global cache, so cross-session sharing (system prompts) counts.
             Mooncake conversation and tool/agent ids live in separate spaces and
             are simulated separately.
  session -- released hashes, per-session clock only (Weka).
  synth   -- no hashes (TraceLab, Copilot-Azure): per-session prefix chains
             generated on the fly with synth="logical" (append-only growth;
             upper bound, no cross-session sharing).  These traces also REPORT the
             deployed provider cache's cached tokens; we show that number side by
             side ("reported") and bin both by the preceding idle gap.
Metrics: infinite-cache hit, TTL sweep (TTL measured on idle time where request
end is known), hit by position (within turn for agentic traces with turns,
within session for chat), hit vs idle gap (reported vs TTL-5min).
1.7: cached / uncached prefill / decode token shares and relative cost under an
assumed price ratio (PRICE).  Cached tokens = reported where the trace has
them, else the infinite-cache simulation.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from agentgen import cachesim as cs

from .common import (ORDER, SOURCES, Results, has, load, no_data_panel,
                     plt_setup, savefig, style)

TTLS = [60, 300, 1800, 3600]
PRICE = {"uncached": 1.0, "cached": 0.1, "decode": 5.0}
COLS = ["session_id", "req_idx", "turn_idx", "kind", "t_abs", "t_rel", "in_tokens", "new_tokens",
        "cached_tokens_reported", "out_tokens", "block_size", "gap_before_s", "latency_s"]
GAP_BINS = [-np.inf, 10, 60, 120, 300, 600, 1800, 3600, np.inf]


def _hit(res) -> float:
    return cs.token_weighted_hit_ratio(res)


def _sim(df, kind, **kw):
    if kind == "synth":
        return cs.simulate(df, scope="session", synth="logical", **kw)
    if kind == "global":
        return cs.simulate(df, scope="global", **kw)
    return cs.simulate(df, scope="session", **kw)


def _position_table(df, res, agentic_turns: bool):
    if agentic_turns:
        t = cs.hit_by_step(df, res, max_pos=20)
    else:  # chat: each turn is one request, so position = turn number in session
        d = df.drop(columns=["turn_idx"], errors="ignore")
        t = cs.hit_by_step(d, res, max_pos=20)
    return t["token_hit_ratio"]


def _per_source(k, res: Results):
    src = SOURCES[k]
    cols = COLS + (["hash_ids"] if src.cache != "synth" else [])
    df = load(k, columns=cols)
    if df is None or not len(df):
        return None
    if src.cache == "global" and df["session_id"].isna().all():
        df = df.assign(session_id=[f"r{i}" for i in range(len(df))], req_idx=0.0)
    df = df.copy()
    df["session_id"] = df["session_id"].astype(object)
    df["req_idx"] = df["req_idx"].fillna(0).astype("int64")
    if "latency_s" in df:
        df["latency_s"] = pd.to_numeric(df["latency_s"], errors="coerce")
    out = {"ttl": {}, "pos": None, "gap": None}
    inf = _sim(df, src.cache, mode="infinite")
    out["inf"] = _hit(inf)
    res.put("hit_inf", k, out["inf"])
    for ttl in TTLS:
        r = _sim(df, src.cache, mode="ttl", ttl_s=float(ttl))
        out["ttl"][ttl] = _hit(r)
        res.put(f"hit_ttl_{ttl}", k, out["ttl"][ttl])
        if ttl == 300:
            r5 = r
    reported = None
    if has(df, "cached_tokens_reported"):
        reported = pd.DataFrame({"hit_tokens": df["cached_tokens_reported"].clip(upper=df["in_tokens"]),
                                 "in_tokens": df["in_tokens"]}, index=df.index)
        out["reported"] = _hit(reported)
        res.put("hit_reported", k, out["reported"])
    # hit by position
    turns = src.role == "agentic" and has(df, "turn_idx")
    if src.sessions != "no":
        pos = _position_table(df, reported if reported is not None else inf, turns)
        out["pos"] = pos
        res.put("hit_pos0", k, float(pos.iloc[0]))
        if len(pos) > 1:
            res.put("hit_pos1", k, float(pos.iloc[1]))
        if len(pos) > 2:
            res.put("hit_pos2plus", k, float(pos.iloc[2:].mean()))
        if reported is not None:
            res.put("hit_pos0_sim5m", k, float(_position_table(df, r5, turns).iloc[0]))
    # hit vs idle gap (end-to-start idle where known)
    if has(df, "gap_before_s"):
        g = {"sim_ttl5m": cs.hit_vs_gap(df, r5, bins=GAP_BINS)["token_hit_ratio"],
             "sim_inf": cs.hit_vs_gap(df, inf, bins=GAP_BINS)["token_hit_ratio"]}
        if reported is not None:
            g["reported"] = cs.hit_vs_gap(df, reported, bins=GAP_BINS)["token_hit_ratio"]
            gr = g["reported"]
            res.put("rep_hit_gap_2_5m", k, float(gr.iloc[3]))
            res.put("rep_hit_gap_5_10m", k, float(gr.iloc[4]))
            res.put("rep_hit_gap_gt1h", k, float(gr.iloc[-1]))
            res.put("rep_hit_gap_lt10s", k, float(gr.iloc[0]))
        res.put("inf_hit_gap_min", k, float(g["sim_inf"].min()))
        out["gap"] = g
    # 1.7 composition
    cached = (reported if reported is not None else inf)["hit_tokens"].fillna(0).to_numpy()
    tot_in = df["in_tokens"].fillna(0).to_numpy()
    cached = np.minimum(cached, tot_in)
    tok = np.array([cached.sum(), (tot_in - cached).sum(), df["out_tokens"].fillna(0).sum()], float)
    cost = tok * np.array([PRICE["cached"], PRICE["uncached"], PRICE["decode"]])
    for name, a in (("tok", tok), ("cost", cost)):
        a = a / a.sum()
        res.put(f"{name}_share_cached", k, a[0]); res.put(f"{name}_share_uncached", k, a[1])
        res.put(f"{name}_share_decode", k, a[2])
    out["cost"] = cost
    out["cached_basis"] = "reported" if reported is not None else "sim_inf"
    return out


def run(res: Results, data_dir=None):
    results = {}
    for k in ORDER:
        if SOURCES[k].cache is None:
            continue
        r = _per_source(k, res)
        if r is not None:
            results[k] = r
            res.note(f"[1.4] {k}: scope={SOURCES[k].cache}, cost basis={r['cached_basis']}")
    import pickle
    from .common import OUT_DIR
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "s1_plot_cache.pkl", "wb") as f:
        pickle.dump(results, f)
    plot(results)
    return results


def plot(results):
    plt = plt_setup()
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.2), gridspec_kw={"width_ratios": [1, 1.15, 1.1]})
    ax = axs[0]; drawn = False
    for k, r in results.items():
        x = list(r["ttl"]) + [3e5]; y = list(r["ttl"].values()) + [r["inf"]]
        ax.plot(x, y, marker="o", markersize=2.5, **style(k)); drawn = True
        if "reported" in r:
            ax.plot([4e5], [r["reported"]], marker="*", markersize=6, color=style(k)["color"], linestyle="none")
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_title("Simulated hit vs. TTL")
    ax.set_xticks([60, 300, 3600, 3e5]); ax.set_xticklabels(["1m", "5m", "1h", r"$\infty$"])
    ax.set_ylabel("token-weighted hit"); ax.text(4e5, 0.05, "★ = deployed", fontsize=5.5, ha="right", color="#52514e")
    if not drawn:
        no_data_panel(ax)
    ax = axs[1]; drawn = False
    labels = ["<10s", "10-60s", "1-2m", "2-5m", "5-10m", "10-30m", "30-60m", ">1h"]
    for k, r in results.items():
        if r["gap"] is None or "reported" not in r["gap"]:
            continue
        st = style(k)
        ax.plot(range(len(labels)), r["gap"]["reported"].values, marker="o", markersize=2.5,
                color=st["color"], linestyle="-", label=f"{st['label']} deployed")
        ax.plot(range(len(labels)), r["gap"]["sim_inf"].values, color=st["color"], linestyle=":",
                label=f"{st['label']} sim. $\\infty$")
        drawn = True
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, fontsize=6)
    ax.axvspan(3.5, 5.5, color="#f3e1d6", zorder=0)
    ax.set_ylim(0, 1.02); ax.set_title("Hit vs. preceding idle gap"); ax.set_xlabel("idle gap")
    if drawn:
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], color="#52514e", ls="-"), Line2D([], [], color="#52514e", ls=":")],
                  ["deployed (reported)", "idealized sim."], fontsize=5.5, frameon=False, loc="lower left")
    else:
        no_data_panel(ax)
    ax = axs[2]
    ks = [k for k in results if results[k]["cost"].sum() > 0]
    cols = ["#2a78d6", "#a8c8ee", "#eb6834"]
    names = ["cached prefill", "uncached prefill", "decode"]
    for i, k in enumerate(ks):
        c = results[k]["cost"] / results[k]["cost"].sum(); left = 0
        for j in range(3):
            ax.barh(i, c[j], left=left, color=cols[j], height=0.7, edgecolor="white", linewidth=1,
                    label=names[j] if i == 0 else None)
            left += c[j]
    ax.set_yticks(range(len(ks))); ax.set_yticklabels([SOURCES[k].label for k in ks], fontsize=6)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.grid(False, axis="y")
    ax.set_title("Cost share (price 0.1:1:5)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=3, frameon=False, fontsize=5.5)
    fig.tight_layout()
    h, l = axs[0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="lower center", ncol=min(7, len(h)), frameon=False, bbox_to_anchor=(0.35, -0.1),
                   fontsize=6)
    savefig(fig, "s1_cache")
