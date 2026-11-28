"""Validate agentgen.cachesim against TraceLab's published numbers and look for the idle-gap cliff on Weka.

python -m agentgen.metrics.cachesim_validation [tracelab] [weka]
Writes data/processed/cachesim_validation/*.csv|pdf and prints markdown fragments used in
data/processed/CACHESIM_VALIDATION.md.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from agentgen import cachesim as cs
from agentgen.ingest.common import PROCESSED
from agentgen.schema import read_parquet

OUT = PROCESSED / "cachesim_validation"
TTLS = [60, 300, 600, 1800, 3600, 4 * 3600]
COLS = ["source", "session_id", "req_idx", "turn_idx", "kind", "t_abs", "t_rel", "in_tokens", "new_tokens",
        "cached_tokens_reported", "out_tokens", "gap_before_s", "latency_s", "parent_session_id"]


def _pct(x):
    return f"{100 * x:.1f}%"


def tracelab():
    df = read_parquet(PROCESSED / "tracelab.parquet", columns=COLS)
    md = ["## TraceLab (synthesized 64-token chains)\n"]
    rows = []
    rep = (df.cached_tokens_reported.sum() / df.in_tokens.sum())
    by_kind_rep = df.groupby("kind").apply(lambda g: g.cached_tokens_reported.sum() / g.in_tokens.sum())
    rows.append(("reported by provider (sum prefix_tokens / sum input)", "deployed", rep, by_kind_rep.get("user"),
                 by_kind_rep.get("tool_result"), "95.7% (user 84.4%, tool 97.5%)"))
    res = {}
    t0 = time.time()
    for synth in ("reported", "logical"):
        r = cs.simulate(df, mode="infinite", synth=synth)
        res[("inf", synth)] = r
        s = cs.summary(df, r)
        rows.append((f"sim infinite, synth={synth}", "infinite", s["token_hit_ratio"], s.get("token_hit_ratio[user]"),
                     s.get("token_hit_ratio[tool_result]"), "95.7% if synth=reported (by construction)" if synth == "reported" else "upper bound (no eviction)"))
    paper = {60: "85.4%", 300: "~94%", 3600: "98.6%"}
    for ttl in TTLS:
        r = cs.simulate(df, mode="ttl", ttl_s=ttl, synth="logical")
        res[(ttl, "logical")] = r
        s = cs.summary(df, r)
        rows.append((f"sim TTL={ttl // 60} min, synth=logical, refresh at end", f"ttl {ttl}s", s["token_hit_ratio"],
                     s.get("token_hit_ratio[user]"), s.get("token_hit_ratio[tool_result]"), paper.get(ttl, "")))
    print(f"tracelab sims: {time.time() - t0:.0f}s", file=sys.stderr)
    tab = pd.DataFrame(rows, columns=["config", "mode", "all", "user", "tool_result", "paper"])
    tab.to_csv(OUT / "tracelab_summary.csv", index=False)

    # Paper's idealized per-step rule (no blocks): step hit = ideal reuse if gap <= TTL else 0
    d = df.sort_values(["session_id", "req_idx"])
    g = d.groupby("session_id", sort=False)
    prev_in = g.in_tokens.shift(1)
    prev_out = g.out_tokens.shift(1)
    first = prev_in.isna()
    reuse_a = np.where(d.in_tokens >= prev_in, prev_in, np.minimum(d.cached_tokens_reported, d.in_tokens))
    reuse_a = np.where(first, 0, reuse_a)
    reuse_b = np.where(first, 0, np.minimum(d.in_tokens, prev_in + prev_out))  # in - fresh, fresh = growth - out
    gap = d.gap_before_s.fillna(np.inf).to_numpy()
    ideal = []
    for ttl in [np.inf] + TTLS:
        ok = gap <= ttl
        ideal.append((ttl, (reuse_a * ok).sum() / d.in_tokens.sum(), (reuse_b * ok).sum() / d.in_tokens.sum()))
    ideal = pd.DataFrame(ideal, columns=["ttl_s", "rule_prevprompt", "rule_prevprompt_plus_output"])
    ideal.to_csv(OUT / "tracelab_idealized_rule.csv", index=False)

    # per-request comparison with reported cache reads
    cmp_rows = []
    for key in [("inf", "logical"), (300, "logical"), (3600, "logical")]:
        r = res[key]
        sim_h = r.hit_tokens / df.in_tokens.where(df.in_tokens > 0)
        rep_h = df.cached_tokens_reported / df.in_tokens.where(df.in_tokens > 0)
        m = sim_h.notna() & rep_h.notna() & (df.req_idx > 0)
        a, b = sim_h[m], rep_h[m]
        agree = ((a >= 0.5) == (b >= 0.5)).mean()
        cmp_rows.append((str(key[0]), np.corrcoef(a, b)[0, 1], (a - b).abs().median(), (a - b).mean(), agree,
                         ((a >= .5) & (b < .5)).mean(), ((a < .5) & (b >= .5)).mean()))
    cmp = pd.DataFrame(cmp_rows, columns=["sim_ttl", "pearson_r", "median_abs_diff", "mean_diff(sim-rep)",
                                          "agree_hit_at_50pct", "sim_hit_rep_miss", "sim_miss_rep_hit"])
    cmp.to_csv(OUT / "tracelab_per_request_vs_reported.csv", index=False)

    # hit vs gap for reported and sim (TTL 5 min)
    hv_rep = cs.hit_vs_gap(df, pd.DataFrame({"hit_tokens": df.cached_tokens_reported.astype(float),
                                             "in_tokens": df.in_tokens.astype(float)}))
    hv_sim = cs.hit_vs_gap(df, res[(300, "logical")])
    hv_inf = cs.hit_vs_gap(df, res[("inf", "logical")])
    hv = pd.DataFrame({"requests": hv_rep.requests, "reported": hv_rep.token_hit_ratio,
                       "sim_ttl5m": hv_sim.token_hit_ratio, "sim_infinite": hv_inf.token_hit_ratio})
    hv.to_csv(OUT / "tracelab_hit_vs_gap.csv")
    step = cs.hit_by_step(df, res[(300, "logical")], max_pos=10)[["requests", "token_hit_ratio"]]
    step["reported"] = cs.hit_by_step(df, pd.DataFrame({"hit_tokens": df.cached_tokens_reported.astype(float),
                                                        "in_tokens": df.in_tokens.astype(float)}), max_pos=10).token_hit_ratio
    step.to_csv(OUT / "tracelab_hit_by_step.csv")

    f = lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else _pct(x)
    md.append("| config | all | user-initiated | tool-result | paper |\n|---|---|---|---|---|")
    for _, r in tab.iterrows():
        md.append(f"| {r.config} | {f(r['all'])} | {f(r.user)} | {f(r.tool_result)} | {r.paper} |")
    md.append("\nPaper's idealized rule computed directly from the trace (no blocks; step = full hit of its ideal "
              "reuse if gap <= TTL else full miss):\n")
    md.append("| TTL | reuse = prev prompt | reuse = prev prompt + prev output |\n|---|---|---|")
    for _, r in ideal.iterrows():
        md.append(f"| {'inf' if np.isinf(r.ttl_s) else f'{r.ttl_s / 60:g} min'} | {_pct(r.rule_prevprompt)} | {_pct(r.rule_prevprompt_plus_output)} |")
    md.append("\nPer-request simulated hit fraction vs reported cache-read fraction (requests with req_idx > 0):\n")
    md.append(cmp.to_markdown(index=False, floatfmt=".3f"))
    md.append("\nHit ratio vs preceding idle gap (token-weighted):\n")
    md.append(hv.to_markdown(floatfmt=".3f"))
    md.append("\nHit ratio by step position within turn (sim TTL 5 min vs reported):\n")
    md.append(step.to_markdown(floatfmt=".3f"))
    _plot_gap(hv, OUT / "tracelab_hit_vs_gap.pdf", "TraceLab")
    return "\n".join(md)


def weka():
    cols = ["source", "session_id", "parent_session_id", "req_idx", "turn_idx", "kind", "t_rel", "t_root_rel",
            "in_tokens", "out_tokens", "hash_ids", "block_size", "gap_before_s", "latency_s"]
    t0 = time.time()
    df = read_parquet(PROCESSED / "weka.parquet", columns=cols)
    df["t_abs"] = np.nan
    print(f"weka load {time.time() - t0:.0f}s", file=sys.stderr)
    md = ["## Weka (native 64-token hash ids)\n"]
    rows, hvs = [], {}
    for scope in ("session", "root"):
        r = cs.simulate(df, mode="infinite", scope=scope)
        rows.append((scope, "infinite", cs.token_weighted_hit_ratio(r)))
        if scope == "session":
            hvs["infinite"] = cs.hit_vs_gap(df, r)
    for ttl in TTLS:
        r = cs.simulate(df, mode="ttl", ttl_s=ttl, scope="session")
        rows.append(("session", f"ttl {ttl // 60} min", cs.token_weighted_hit_ratio(r)))
        if ttl in (300, 3600):
            hvs[f"ttl{ttl // 60}m"] = cs.hit_vs_gap(df, r)
    for cap in (10_000, 100_000):
        r = cs.simulate(df, mode="lru", capacity_blocks=cap, scope="session")
        rows.append(("session", f"lru {cap} blocks/session", cs.token_weighted_hit_ratio(r)))
    print(f"weka sims {time.time() - t0:.0f}s", file=sys.stderr)
    tab = pd.DataFrame(rows, columns=["scope", "mode", "token_hit_ratio"])
    tab.to_csv(OUT / "weka_summary.csv", index=False)
    hv = pd.DataFrame({"requests": hvs["infinite"].requests, "token_share": hvs["infinite"].token_share,
                       **{k: v.token_hit_ratio for k, v in hvs.items()}})
    hv.to_csv(OUT / "weka_hit_vs_gap.csv")
    md.append(tab.to_markdown(index=False, floatfmt=".3f"))
    md.append("\nHit ratio vs preceding idle gap (session scope, token-weighted):\n")
    md.append(hv.to_markdown(floatfmt=".3f"))
    _plot_gap(hv, OUT / "weka_hit_vs_gap.pdf", "Weka")
    return "\n".join(md)


def _plot_gap(hv, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(hv))
    for c in hv.columns:
        if c in ("requests", "token_share"):
            continue
        ax.plot(x, hv[c].values, marker="o", label=c)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i).replace("(-inf, ", "<=").replace(", inf]", "+") for i in hv.index], rotation=45,
                       ha="right", fontsize=7)
    ax.set_ylabel("token-weighted hit ratio")
    ax.set_xlabel("preceding idle gap (s)")
    ax.set_title(f"{title}: prefix hit vs idle gap")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["tracelab", "weka"]
    for w in which:
        txt = {"tracelab": tracelab, "weka": weka}[w]()
        (OUT / f"{w}.md").write_text(txt, encoding="utf-8")
        print(txt)
