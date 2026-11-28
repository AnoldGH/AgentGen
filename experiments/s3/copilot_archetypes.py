"""Archetype check on the Copilot-Azure release (same product as the Copilot paper).

The release has NO user/client ids (STATUS.md), so the paper's per-USER archetype
shares (41.7/30.4/11.0/9.2/7.6) cannot be recovered directly. We do the closest
feasible thing at SESSION level, on the 10% session sample:

  (a) unsupervised: k-means on the session features of ``archetypes.session_features``
      (k chosen by silhouette, and k = 5 forced to compare one-to-one), each cluster
      mapped to the nearest Copilot type by log-distance on tools/turn and tokens/turn;
  (b) rule-based: each session labelled from the paper's own type descriptions
      (no tools -> Chat-only; >= 15 tools/turn -> Deep-loop; exec share >= 0.5 ->
      Terminal; read share >= 0.6 -> Readers; else Coders). Thresholds are ours.

Session shares weight users by their session counts (Coders have the most sessions
per user, 5 vs 1-2), so they are not expected to equal the user shares.
Timestamps: the release's timestamps are call END times; the core loader converts
them to starts (t = timestamp - duration). Features here use only counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from agentgen.gen.archetypes import COPILOT_TYPES, SESSION_CLUSTER_COLS, cluster, session_features
from agentgen.gen.common import prepare_real

TYPES = list(COPILOT_TYPES)


def load(path):
    cols = [c for c in pq.ParquetFile(path).schema_arrow.names if c != "hash_ids"]
    return pd.read_parquet(path, columns=cols)


def rule_label(r) -> str:
    if r["tools_per_turn"] == 0:
        return "Chat-only"
    if r["tools_per_turn"] >= 15:
        return "Deep-loop"
    if r["mix_exec"] >= 0.5:
        return "Terminal"
    if r["mix_read"] >= 0.6:
        return "Readers"
    return "Coders"


def nearest_type(tools, tokens) -> str:
    def dist(t):
        c = COPILOT_TYPES[t]
        return (np.log1p(tools) - np.log1p(c["tools_per_turn"])) ** 2 + \
               (np.log1p(tokens) - np.log1p(c["tokens_per_turn"])) ** 2
    return min(TYPES, key=dist)


def run(path, seed: int = 0) -> dict:
    df = load(path)
    sf = session_features(prepare_real(df), prepared=True)
    sf["client_id"] = sf["client_id"].fillna(sf["session_id"])  # no users in the release
    out = {"n_sessions": len(sf)}
    sf["rule"] = sf.apply(rule_label, axis=1)
    out["rule_share"] = (sf["rule"].value_counts(normalize=True) * 100).reindex(TYPES).fillna(0).to_dict()
    out["rule_medians"] = sf.groupby("rule")[["turns", "tools_per_turn", "tokens_per_turn"]].median() \
        .reindex(TYPES).to_dict(orient="index")
    for tag, k in (("sil", None), ("k5", 5)):
        cr = cluster(sf, SESSION_CLUSTER_COLS, "session_id", "session", seed=seed, force_k=k, n_boot=10)
        med = sf.assign(c=cr.labels).groupby("c")[["turns", "tools_per_turn", "tokens_per_turn"]].median()
        med["share"] = pd.Series(cr.labels).value_counts(normalize=True).sort_index() * 100
        med["type"] = [nearest_type(r.tools_per_turn, r.tokens_per_turn) for r in med.itertuples()]
        out[tag] = {"k": cr.k, "ari": cr.stability_ari, "selection": cr.scores,
                    "clusters": med, "type_share": med.groupby("type")["share"].sum().reindex(TYPES).fillna(0).to_dict()}
    return out


def table(res: dict, path):
    k5 = res["k5"]
    cl = k5["clusters"]
    lines = [r"\begin{table}[h]\centering\small",
             r"\caption{Copilot-Azure (10\% session sample, " + f"{res['n_sessions']:,}".replace(",", "{,}")
             + r" sessions) vs.\ the Copilot paper's user types. \emph{Rules}: the paper's type descriptions as "
             r"session rules (ours). \emph{$k$-means}: $k{=}5$ forced (silhouette prefers $k{=}" + str(res["sil"]["k"])
             + r"$; bootstrap ARI " + f"{k5['ari']:.2f}" + r"), each cluster mapped to the nearest type by "
             r"tools/turn and tokens/turn; its share and medians are shown. The release has no user ids, so all our "
             r"shares and medians are per \emph{session}, the paper's per \emph{user}. Script: "
             r"\texttt{experiments/s3/copilot\_archetypes.py}.}",
             r"\label{tab:s3-copilot}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrr|rrr|rrr}", r"\toprule",
             r" & \multicolumn{3}{c|}{Copilot paper (users)} & \multicolumn{3}{c|}{Rules (sessions)} "
             r"& \multicolumn{3}{c}{$k$-means, $k{=}5$ (sessions)} \\",
             r"Type & \% & tools/turn & tok/turn & \% & tools/turn & tok/turn & \% & tools/turn & tok/turn \\",
             r"\midrule"]
    for t in TYPES:
        c = COPILOT_TYPES[t]
        rm = res["rule_medians"].get(t, {})
        m = cl[cl["type"] == t]
        if len(m):
            km = (f"{m['share'].sum():.1f}", f"{m['tools_per_turn'].median():.1f}",
                  f"{m['tokens_per_turn'].median() / 1e3:.0f}K")
        else:
            km = ("0.0", "--", "--")
        lines.append(" & ".join([t, f"{c['share']:.1f}", f"{c['tools_per_turn']:.1f}",
                                 f"{c['tokens_per_turn'] / 1e3:.0f}K", f"{res['rule_share'][t]:.1f}",
                                 f"{rm.get('tools_per_turn', np.nan):.1f}",
                                 f"{rm.get('tokens_per_turn', np.nan) / 1e3:.0f}K", *km]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).replace("nanK", "--").replace("nan", "--") + "\n")


if __name__ == "__main__":
    import sys
    r = run(sys.argv[1] if len(sys.argv) > 1 else "data/processed/copilot_azure_sample.parquet")
    print(r["rule_share"], r["k5"]["type_share"], r["sil"]["k"])
    print(r["k5"]["clusters"])
