"""Experiment C units: what-if workloads by steering, and a sanity check on real subpopulations.

    python -m experiments.sessions.decision.exp_c --part whatif_tracelab --split 0 [--quick] [--force]
    python -m experiments.sessions.decision.exp_c --part sanity_tracelab --split 0
    python -m experiments.sessions.decision.exp_c --part whatif_weka --split 0 [--max-roots N]

One unit = one (part, split); result ``<out>/exp_c/<part>/split_<i>.parquet``.

whatif_tracelab. The generator fitted on the training developers of the split is steered with ONE
  target (``generate_sessions(target=..., calibrate="sessions")``): median tool wait x0.5/x2/x4,
  median human pause x0.5/x2/x4, median duration x0.5/x2, share of sessions that compact x2.
  Steering reweights which training sessions serve as donors; it does NOT rescale gaps inside a
  session. For contrast, rows of kind "edit" apply the mechanical intervention to the held-out
  REAL sessions (every tool wait / human pause multiplied by the factor), which real traces allow.
whatif_weka. Native profile (trees with hash ids): share of root sessions that spawn subagents
  set to 10/25/75/90% (``Share("has_fanout")``, ``calibrate="rows"``), swept incl. LRU at 1/min.
sanity_tracelab. Held-out developers are split at the median of a per-developer property (median
  over the developer's sessions of tool wait / human pause / duration) into a "low" and a "high"
  group. For each group the generator (fitted on the TRAINING developers only) is steered to the
  group's quartiles of that property (median alone if the three quantiles are refused); the
  steered workload, the unsteered one and replayed training sessions are compared with the
  group's real sessions: hit-ratio-vs-TTL gap and TTL decisions (a) and (b).

Seeds: generator seed = 1000 * split + 10 * (scenario or group index) + seed index; replay and
the schedule use the split index.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from agentgen.sessions import phi
from agentgen.sessions import target as T
from agentgen.sessions.generate import fit, generate_sessions
from agentgen.sessions.types import to_unified

from . import core

PARTS = ("whatif_tracelab", "sanity_tracelab", "whatif_weka")
PROPS = {"tool_wait_med_s": "tool wait", "human_pause_med_s": "human pause", "duration_s": "duration"}
SCENARIOS = [("base", None, 1.0)]
SCENARIOS += [(f"tool wait x{f:g}", "tool_wait_med_s", f) for f in (0.5, 2, 4)]
SCENARIOS += [(f"human pause x{f:g}", "human_pause_med_s", f) for f in (0.5, 2, 4)]
SCENARIOS += [(f"duration x{f:g}", "duration_s", f) for f in (0.5, 2)]
SCENARIOS += [("compaction share x2", "compacted", 2.0)]
FANOUT_SHARES = (0.10, 0.25, None, 0.75, 0.90)


def unit_path(cfg, part: str, split: int):
    return cfg.out / "exp_c" / part / f"split_{split}.parquet"


def _target(prop, factor):
    if prop is None:
        return None
    if prop == "compacted":
        return T.Share("compactions > 0", factor=factor)
    return T.Quantile(prop, 0.5, factor=factor)


def _props(frame) -> dict:
    g = phi.session_features(frame, extra=True, engine="closed")
    out = {p: float(np.nanmedian(g[p])) if g[p].notna().any() else np.nan for p in PROPS}
    out["compacted"] = float((g["compactions"] > 0).mean())
    out["calls_med"] = float(np.nanmedian(g["calls"]))
    return out


def describe(r: dict, lru: dict | None = None) -> dict:
    """Decision summary of one sweep: achievable hit ratio, chosen TTLs, hit at the chosen TTL."""
    a = core.choose_ttl_target(r, core.SLACK)
    b = core.choose_ttl_cost(r, core.PRICE_REF)
    at = lambda x: r["hit_unbounded"] if np.isinf(x) else float(r["hit_ttl"][int(np.argmin(np.abs(r["ttls"] - x)))])
    out = {"hit_unbounded": r["hit_unbounded"], "hit_60": at(60.0), "hit_300": at(300.0), "hit_3600": at(3600.0),
           "ttl_a": a, "ttl_b": b, "hit_at_b": at(b), "cost_b": float(core.cost_curve(r, core.PRICE_REF).min()),
           "calls": r["calls"], "in_tokens": r["in_tokens"], "ttls": r["ttls"], "curve": r["hit_ttl"]}
    if lru is not None:
        out["cap_c"] = core.choose_capacity(lru, core.SLACK)
    return out


def edit_gaps(df: pd.DataFrame, which: str, factor: float) -> pd.DataFrame:
    """Mechanical intervention on real sessions: multiply every tool wait (gap before a call inside
    a turn) or human pause (gap before a turn-opening call other than the first) by ``factor``."""
    d = df.sort_values(["session_id", "req_idx"], kind="stable").copy()
    sid = d["session_id"].to_numpy()
    first = np.ones(len(d), bool)
    first[1:] = sid[1:] != sid[:-1]
    turn = pd.to_numeric(d["turn_idx"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    opens = first | (turn != np.roll(turn, 1))
    gap = pd.to_numeric(d["gap_before_s"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    sel = (~first) & (opens if which == "human_pause_med_s" else ~opens) & ~np.isnan(gap)
    extra = np.where(sel, (factor - 1.0) * np.maximum(gap, 0.0), 0.0)
    cum = pd.Series(extra).groupby(pd.factorize(sid)[0]).cumsum().to_numpy()
    d["t_rel"] = pd.to_numeric(d["t_rel"], errors="coerce").to_numpy(dtype=float) + cum
    d["gap_before_s"] = np.where(np.isnan(gap), np.nan, gap + extra)
    return d


def _gen(model, n, seed, target=None, calibrate="sessions", **kw):
    return to_unified(generate_sessions(model, n, seed=seed, target=target,
                                        calibrate=calibrate if target is not None else None, **kw), validate=False)


# ------------------------------------------------------------------------------ units
def whatif_tracelab(cfg, split, max_roots, log) -> pd.DataFrame:
    train, test = core.split_developers(core.load("tracelab", max_roots), split)
    model = fit(train)
    rows = []
    for si, (name, prop, factor) in enumerate(SCENARIOS):
        for k in cfg.whatif_seeds:
            tic = time.time()
            row = {"scenario": name, "prop": prop or "", "factor": factor, "kind": "steered", "seed": k, "refused": ""}
            try:
                g = _gen(model, cfg.n_whatif, 1000 * split + 10 * si + k, _target(prop, factor))
            except T.TargetError as e:
                log(f"    {name}: refused ({e})")
                rows.append({**row, "refused": str(e)[:200]})
                continue
            r = core.sweep(g, cfg.ttls_fine)
            rows.append({**row, **_props(g), **describe(r)})
            log(f"    {name:<22} seed {k}: unbounded {r['hit_unbounded']:.4f} ttl_a {core.ttl_label(rows[-1]['ttl_a'])} "
                f"ttl_b {core.ttl_label(rows[-1]['ttl_b'])} ({time.time() - tic:.0f}s)")
    for name, prop, factor in SCENARIOS:     # mechanical edits of the held-out real sessions
        if prop not in (None, "tool_wait_med_s", "human_pause_med_s"):
            continue
        e = test if prop is None else edit_gaps(test, prop, factor)
        r = core.sweep(e, cfg.ttls_fine)
        rows.append({"scenario": name, "prop": prop or "", "factor": factor, "kind": "edit", "seed": 0, "refused": "",
                     **_props(e), **describe(r)})
    return pd.DataFrame(rows)


def sanity_tracelab(cfg, split, max_roots, log) -> pd.DataFrame:
    train, test = core.split_developers(core.load("tracelab", max_roots), split)
    model = fit(train)
    ft = phi.session_features(test, extra=True, engine="closed")
    rows = []
    gi = 0
    for prop in PROPS:
        dev = ft.groupby("client_id")[prop].median().dropna()
        cut = float(dev.median())
        for grp, devs in (("low", dev.index[dev <= cut]), ("high", dev.index[dev > cut])):
            gi += 1
            seed = 1000 * split + 10 * gi
            sub = test[test["client_id"].isin(set(devs))]
            fs = ft[ft["client_id"].isin(set(devs))]
            n = int(sub["session_id"].nunique())
            if n == 0 or not fs[prop].notna().any():
                continue
            qv = {q: float(np.nanquantile(fs[prop], q)) for q in (0.25, 0.5, 0.75)}
            W = {"truth": sub, "unsteered": _gen(model, n, seed), "replay": phi.anchor_replay(train, n, split)}
            how = "quartiles"
            try:
                W["steered"] = _gen(model, n, seed, T.Target([T.Quantile(prop, q, value=v) for q, v in qv.items()]))
            except T.TargetError:
                how = "median"
                try:
                    W["steered"] = _gen(model, n, seed, T.Quantile(prop, 0.5, value=qv[0.5]))
                except T.TargetError as e:
                    how = f"refused: {str(e)[:150]}"
            res = {w: {"ttl": core.sweep(d, cfg.ttls_fine)} for w, d in W.items()}
            dec = pd.DataFrame(core.decisions(res))
            Tt = res["truth"]["ttl"]
            dT = describe(Tt)
            for w in W:
                R = res[w]["ttl"]
                da = dec[(dec.workload == w) & (dec.decision == "a_ttl_target") & (dec.param == core.SLACK)].iloc[0]
                db = dec[(dec.workload == w) & (dec.decision == "b_ttl_cost")]
                dR = describe(R)
                rows.append({"prop": prop, "group": grp, "workload": w, "how": how, "n_sessions": n, "n_devs": len(devs),
                             "target_median": qv[0.5], "train_median": float(np.nanmedian(model.features[prop])),
                             "realised_median": _props(W[w])[prop],
                             "hit_unbounded": R["hit_unbounded"], "hit_300": dR["hit_300"],
                             "curve_gap": float(np.abs(np.r_[R["hit_ttl"], R["hit_unbounded"]]
                                                       - np.r_[Tt["hit_ttl"], Tt["hit_unbounded"]]).max()),
                             "curve_mae": float(np.abs(R["hit_ttl"] - Tt["hit_ttl"]).mean()),
                             "hit300_err": abs(dR["hit_300"] - dT["hit_300"]),
                             "ttl_a": da["chosen"], "ttl_a_truth": da["truth_choice"], "a_shortfall": da["shortfall"],
                             "a_abs_log2": abs(da["log2_ratio"]),
                             "b_regret": float(db["regret"].mean()), "b_abs_log2": float(db["log2_ratio"].abs().mean()),
                             "ttls": R["ttls"], "curve": R["hit_ttl"]})
            log(f"    sanity {prop:<18} {grp:<4} n={n:<5} target median {qv[0.5]:.3g} ({how}) | curve gap "
                + ", ".join(f"{r['workload']} {r['curve_gap']:.3f}" for r in rows[-len(W):] if r["workload"] != "truth"))
    return pd.DataFrame(rows)


def whatif_weka(cfg, split, max_roots, log) -> pd.DataFrame:
    train, test = core.split_developers(core.load("weka_full", max_roots), split)
    n = int(core.root_ids(test).nunique())
    del test
    model = fit(train, pool_df=train)
    base = float((model.features["children"] > 0).mean())
    rate_name = next(iter(cfg.rates))
    rows = []
    for si, share in enumerate(FANOUT_SHARES):
        tic = time.time()
        name = "base" if share is None else f"spawning roots {share:.0%}"
        row = {"scenario": name, "prop": "has_fanout", "factor": base if share is None else share, "kind": "steered",
               "seed": 0, "refused": "", "train_share": base, "rate": rate_name}
        try:
            g = _gen(model, n, 1000 * split + 10 * si, None if share is None else T.Share("has_fanout", value=share),
                     calibrate="rows")
        except T.TargetError as e:
            log(f"    {name}: refused ({e})")
            rows.append({**row, "refused": str(e)[:200]})
            continue
        kids = g.loc[g["parent_session_id"].notna(), ["session_id", "parent_session_id"]].drop_duplicates()
        r = core.sweep(g, cfg.ttls_fine, cfg.caps_tok, cfg.rates[rate_name], n_starts=n, seed=split)
        rows.append({**row, "spawn_share": float(kids["parent_session_id"].nunique() / n),
                     "children_per_root": float(len(kids) / n), **describe(r, r),
                     "caps_tok": r["caps_tok"], "hit_lru": r["hit_lru"]})
        log(f"    {name:<22} realised {rows[-1]['spawn_share']:.2f}: unbounded {r['hit_unbounded']:.4f} "
            f"ttl_a {core.ttl_label(rows[-1]['ttl_a'])} ttl_b {core.ttl_label(rows[-1]['ttl_b'])} "
            f"cap {core.cap_label(rows[-1]['cap_c'])} ({time.time() - tic:.0f}s, peak {core.peak_rss_mb():.0f} MB)")
        del g
    return pd.DataFrame(rows)


def run_unit(cfg, part: str, split: int, max_roots: int | None = None, force: bool = False, log=print):
    p = unit_path(cfg, part, split)
    if p.exists() and not force:
        log(f"skip {p.name}: exists")
        return p
    tic = time.time()
    source = "weka_full" if part == "whatif_weka" else "tracelab"
    max_roots = max_roots or cfg.max_roots.get(source)
    log(f"[{part} split {split}] kernel {core.KERNEL}")
    df = {"whatif_tracelab": whatif_tracelab, "sanity_tracelab": sanity_tracelab, "whatif_weka": whatif_weka}[part](
        cfg, split, max_roots, log)
    core.write_unit(df, p, tic, part=part, split=split, max_roots=max_roots or 0, kernel=core.KERNEL, quick=cfg.quick)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", required=True, choices=PARTS)
    ap.add_argument("--split", type=int, required=True)
    ap.add_argument("--max-roots", type=int)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    run_unit(core.config(a.quick), a.part, a.split, a.max_roots, a.force)


if __name__ == "__main__":
    main()
