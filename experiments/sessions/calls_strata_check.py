"""Floor-free check of the call model's new-token distribution (W3 follow-up).

    python -m experiments.sessions.calls_strata_check [tracelab|copilot_azure_sample] [n_sessions]

Fits ``calls.fit_calls`` on the TRAINING side of split 0, generates one session for each of
``n_sessions`` training rows (exact features in) and compares generated with real per-call new
tokens of the SAME sessions: pooled, within deciles of the session median, and by kind of call
(append / rewrite = prompt shrank without compaction / compaction). No held-out data is read, so
the numbers do not depend on the harness floor and can be used to choose a design.
Writes ``out/calls/strata_<source>.json``.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import agentgen  # noqa: F401
from agentgen.sessions import phi
from agentgen.sessions.calls import fit_calls
from agentgen.sessions.types import to_unified

from .evaluate import OUT, load, split_developers
from .variants_calls import generate_from_rows

Q = [.05, .25, .5, .75, .95, .99]


def per_call(d: pd.DataFrame) -> pd.DataFrame:
    first = d["first"].to_numpy(bool)
    code = d["_s"].to_numpy()
    inn = d["in_tokens"].to_numpy(float)
    prev = np.where(first, np.nan, np.roll(inn, 1))
    comp = d["compaction"].to_numpy(bool)
    new = d["new_tokens"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        shr = ~first & (inn < prev) & ~comp
    med = phi._gmedian(new, ~first, code, code.max() + 1)[code]
    typ = np.where(comp, "compaction", np.where(shr, "rewrite", "append"))
    m = ~first
    return pd.DataFrame({"s": code[m], "new": new[m], "med": med[m], "type": typ[m], "prompt": inn[m],
                         "res": np.log((new[m] + 1) / (med[m] + 1))})


def compare(R: pd.DataFrame, G: pd.DataFrame) -> dict:
    out = {"pooled_w1_log_new": phi.w1(R["new"], G["new"]), "pooled_w1_log_prompt": phi.w1(R["prompt"], G["prompt"]),
           "share_new_zero": [float((R["new"] == 0).mean()), float((G["new"] == 0).mean())],
           "type_share": {t: [float((R["type"] == t).mean()), float((G["type"] == t).mean())]
                          for t in ("append", "rewrite", "compaction")},
           "w1_log_new_by_type": {t: phi.w1(R.loc[R["type"] == t, "new"], G.loc[G["type"] == t, "new"])
                                  for t in ("append", "rewrite", "compaction")},
           "residual_q05_25_50_75_95_99": {"real": [float(v) for v in R["res"].quantile(Q)],
                                           "generated": [float(v) for v in G["res"].quantile(Q)]},
           "deciles": []}
    edges = R.groupby("s")["med"].first().quantile(np.linspace(0.1, 0.9, 9)).to_numpy()
    for b in range(10):
        r, g = R[np.digitize(R["med"], edges) == b], G[np.digitize(G["med"], edges) == b]
        if len(r) < 20 or len(g) < 20:
            continue
        out["deciles"].append({"decile": b + 1, "median_lo": float(r["med"].min()), "n_real": int(len(r)),
                               "w1_log_new": phi.w1(r["new"], g["new"]),
                               "res_real": [round(float(v), 2) for v in r["res"].quantile(Q)],
                               "res_gen": [round(float(v), 2) for v in g["res"].quantile(Q)]})
    return out


def main(source: str = "tracelab", n_sessions: int = 4000, seed: int = 0, tag: str = "", **fit_kw):
    train, _ = split_developers(load(source), 0)
    model = fit_calls(train, **fit_kw)
    f = model.train_features
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(f), min(n_sessions, len(f)), replace=False))
    sub = f.iloc[pick].reset_index(drop=True)
    d = phi.prep(train[train["session_id"].isin(set(sub["session_id"]))])
    g = phi.prep(to_unified(generate_from_rows(model, sub, rng), validate=False))
    gf = phi.session_features(g, prepared=g).set_index("session_id").loc[[f"w3-{i}" for i in range(len(sub))]]
    res = compare(per_call(d), per_call(g))
    e = np.abs(gf["new_tokens_med"].to_numpy() - sub["new_tokens_med"].to_numpy())
    res["new_tokens_med_within_1_token"] = float((e[~np.isnan(e)] <= 1).mean())
    res["compactions_exact"] = float((gf["compactions"].to_numpy() == sub["compactions"].to_numpy()).mean())
    R, G = phi.summarize(d, engine="closed", lru=False), phi.summarize(g, engine="closed", lru=False)
    res["hit_ratio_real_generated"] = {k: [round(R["scalars"][k], 4), round(G["scalars"][k], 4)]
                                       for k in ("hit_unbounded", "hit_ttl5", "hit_ttl60")}
    res["pooled_w1_log_out"] = phi.w1(R["calls"]["out_tokens"], G["calls"]["out_tokens"])
    print(f"== {source}{tag}: {len(sub)} training sessions, generated vs. real (same sessions)")
    print(json.dumps({k: v for k, v in res.items() if k != "deciles"}, indent=1))
    print(pd.DataFrame(res["deciles"]).to_string(index=False))
    (OUT / "calls").mkdir(parents=True, exist_ok=True)
    (OUT / "calls" / f"strata_{source}{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "tracelab", int(a[1]) if len(a) > 1 else 4000, tag=a[2] if len(a) > 2 else "")
