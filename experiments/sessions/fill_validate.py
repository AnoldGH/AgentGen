"""W5 validation: prefix-structure fill (``agentgen.sessions.fill``). Findings: FILL_NOTES.md.

    python -m experiments.sessions.fill_validate --stage characterize   # deviations from a growing chain
    python -m experiments.sessions.fill_validate --stage holdout        # held-out Weka roots, anchors
    python -m experiments.sessions.fill_validate --stage sweep          # error vs. distance and stretch
    python -m experiments.sessions.fill_validate --stage tracelab       # TraceLab-shaped skeletons
    python -m experiments.sessions.fill_validate --stage all

Outputs in ``out/fill/``. Held-out protocol: Weka has no developers, so ROOT sessions are split
70/30 (children follow their root), ``SPLITS`` x ``SEEDS``; the pool is built from the training
roots only; the held-out sessions are stripped of their hash ids, filled, and scored against
their true ids with ``phi.compare_summaries`` (engine "cachesim" on both sides, same clock).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import agentgen  # noqa: F401
from agentgen import cachesim
from agentgen.gen.common import attach_hash_ids
from agentgen.sessions import fill as F
from agentgen.sessions import phi
from agentgen.sessions.types import from_unified

from .evaluate import load

OUT = Path(__file__).resolve().parent / "out" / "fill"
SPLITS = (0, 1, 2)
SEEDS = (0, 1)
L2 = ["hit_unbounded", "hit_lru", "hit_ttl1", "hit_ttl5", "hit_ttl10", "hit_ttl60", "hit_by_pos", "hit_vs_gap",
      "kv_ttl5", "kv_session", "f_cacheable_share"]


def sort_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True)


def split_roots(df: pd.DataFrame, seed: int, frac_train: float = 0.7):
    root = df["parent_session_id"].where(df["parent_session_id"].notna(), df["session_id"])
    roots = np.array(sorted(root.unique()))
    np.random.default_rng(seed).shuffle(roots)
    m = root.isin(set(roots[:int(round(frac_train * len(roots)))]))
    return df[m], df[~m]


def skeletons(df: pd.DataFrame, size_only_new: bool = False) -> list:
    """Sessions of a sorted frame with the hash ids withheld. ``size_only_new``: new_tokens is
    recomputed from the prompt sizes alone (growth, or the whole prompt after a shrink)."""
    d = df.drop(columns=[c for c in ("hash_ids", "block_size") if c in df])
    if size_only_new:
        d = d.assign(new_tokens=np.nan)
    return from_unified(d, features=False)


def with_hashes(df_sorted: pd.DataFrame, sessions: list) -> pd.DataFrame:
    """The frame (sorted by session, req_idx) with ``hash_ids`` taken from filled sessions."""
    hs = [c.hash_ids for s in sorted(sessions, key=lambda s: s.id) for c in s.calls]
    assert len(hs) == len(df_sorted)
    out = df_sorted.copy()
    col = np.empty(len(hs), dtype=object)
    col[:] = hs
    out["hash_ids"] = col
    out["block_size"] = F.BLOCK
    return out


def sim_frame(df_sorted: pd.DataFrame) -> pd.DataFrame:
    """The pure simulated chain (``attach_hash_ids``) on the same skeletons."""
    return with_hashes(df_sorted, F.fill_sessions(skeletons(df_sorted), None, np.random.default_rng(0)))


def sim_side_frame(df_sorted: pd.DataFrame) -> pd.DataFrame:
    """Extra anchor, no pool: side calls are fresh, every main call keeps min(own, previous MAIN
    call) blocks of the previous main call. A hand rule that knows about side calls only."""
    out, nxt = [], 1 << 40
    for _, g in df_sorted.groupby("session_id", sort=False):
        nb = F.n_blocks(g["in_tokens"].to_numpy())
        typ = F.call_types(nb)
        prev = np.empty(0, np.int64)
        for n, t in zip(nb.tolist(), typ.tolist()):
            keep = min(n, len(prev)) if t in (F.GROW, F.RESUME) else 0
            h = np.concatenate([prev[:keep], np.arange(nxt, nxt + n - keep, dtype=np.int64)])
            nxt += n - keep
            if t != F.SIDE:
                prev = h
            out.append(h)
    d = df_sorted.copy()
    col = np.empty(len(out), dtype=object)
    col[:] = out
    d["hash_ids"], d["block_size"] = col, F.BLOCK
    return d


def root_scope(df: pd.DataFrame) -> dict:
    """Token-weighted hit ratios with one cache per root tree (children can hit parent/siblings)."""
    inn = df["in_tokens"].to_numpy(float).sum()
    ch = df["parent_session_id"].notna().to_numpy()
    r = cachesim.simulate(df, mode="infinite", scope="root")
    t = cachesim.simulate(df, mode="ttl", ttl_s=300.0, scope="root")
    return {"root_unbounded": float(r["hit_tokens"].sum() / inn), "root_ttl5": float(t["hit_tokens"].sum() / inn),
            "root_unbounded_children": float(r["hit_tokens"][ch].sum() / max(df["in_tokens"][ch].sum(), 1))}


def session_hits(df_sorted: pd.DataFrame) -> pd.DataFrame:
    """Per session: prompt blocks and unbounded session-scope hit blocks (from the trie pattern)."""
    P = F.extract_patterns(df_sorted)
    g = P.groupby("session_id", sort=True).agg(blocks=("n", "sum"), hit=("shared", "sum"),
                                              xhit=("xshared", "sum"), is_child=("is_child", "first"),
                                              calls=("n", "size"))
    g["share"] = g["hit"] / g["blocks"].clip(lower=1)
    return g


# ------------------------------------------------------------------------- characterize
def characterize(df: pd.DataFrame, log=print) -> dict:
    d = sort_frame(df)
    P = F.extract_patterns(d)
    assert P["trie_ok"].all()
    P["typ"] = np.concatenate([F.call_types(g["n"].to_numpy()) for _, g in P.groupby("session_id", sort=False)])
    P["n_ref"] = 0
    off = P.groupby("session_id", sort=False).cumcount()
    base = np.arange(len(P)) - off.to_numpy()
    has = P["ref"].to_numpy() >= 0
    P.loc[has, "n_ref"] = P["n"].to_numpy()[(base + P["ref"].to_numpy())[has]]
    P["lag"] = np.where(has, P["local"] - P["ref"], 0)
    nf = P[P["local"] > 0].copy()
    full = nf["shared"] == nf["n_ref"]
    c = pd.Series("partial (diverges inside the reference)", index=nf.index)
    c[nf["shared"] == 0] = "fresh (no shared prefix)"
    c[full & (nf["lag"] == 1)] = "grows from the previous call"
    c[full & (nf["lag"] > 1)] = "grows from an older call"
    c[(~full) & (nf["shared"] == nf["n"])] = "truncation (prefix of the reference)"
    nf["cls"] = c
    rows = []
    for name, m in (("main", ~nf["is_child"]), ("subagent", nf["is_child"])):
        x = nf[m]
        t = x.groupby("cls").agg(calls=("n", "size"), blocks=("n", "sum"), hit=("shared", "sum"))
        t["calls_pct"] = 100 * t["calls"] / t["calls"].sum()
        t["blocks_pct"] = 100 * t["blocks"] / t["blocks"].sum()
        t["hit_share"] = t["hit"] / t["blocks"]
        t.insert(0, "stream", name)
        rows.append(t.reset_index())
    cls = pd.concat(rows, ignore_index=True)
    typ = P.groupby(["is_child", "typ"]).agg(calls=("n", "size"), blocks=("n", "sum"), hit=("shared", "sum"))
    typ["hit_share"] = typ["hit"] / typ["blocks"]
    typ = typ.reset_index()
    typ["typ"] = typ["typ"].map(dict(enumerate(F.TYPE_NAMES)))
    ch = P[P["is_child"]]
    f = ch[ch["typ"] == F.FIRST]
    info = {
        "calls": int(len(P)), "trie_violations": int((~P["trie_ok"]).sum()),
        "calls_with_shared_prefix": int((P["shared"] > 0).sum()),
        "pure_chain_sessions_roots": float((nf[~nf.is_child].groupby("session_id")["cls"].agg(
            lambda s: (s == "grows from the previous call").all())).mean()),
        "pure_chain_sessions_children": float((nf[nf.is_child].groupby("session_id")["cls"].agg(
            lambda s: (s == "grows from the previous call").all())).mean()),
        "child_first_main_shared_with": {k: float(v) for k, v in f["xkind"].map(
            {0: "nothing", 1: "sibling", 2: "parent"}).value_counts(normalize=True).items()},
        "child_first_main_sibling_blocks_median": float(f.loc[f.xkind == 1, "xshared"].median()),
        "child_first_main_sibling_share_median": float((f.loc[f.xkind == 1, "xshared"] / f.loc[f.xkind == 1, "n"]).median()),
        "child_parent_blocks_median": float(ch.loc[ch.xkind == 2, "xshared"].median()),
        "first_call_blocks_median_root": float(P[(~P.is_child) & (P.local == 0)]["n"].median()),
        "first_call_is_side_root": float((P[(~P.is_child) & (P.local == 0)]["typ"] == F.SIDE).mean()),
        "hit_unbounded_session_scope": float(P["shared"].sum() / P["n"].sum()),
        "hit_unbounded_root_scope": float(np.maximum(P["shared"], P["xshared"]).sum() / P["n"].sum()),
        "hit_unbounded_children_session_scope": float(ch["shared"].sum() / ch["n"].sum()),
        "hit_unbounded_children_root_scope": float(np.maximum(ch["shared"], ch["xshared"]).sum() / ch["n"].sum()),
    }
    part = nf[nf["cls"].str.startswith("partial")]
    info["partial_lost_blocks_q"] = {str(q): float(v) for q, v in
                                     (part["n_ref"] - part["shared"]).quantile([.25, .5, .75, .95]).items()}
    # how wrong is the pure growing chain
    R = phi.summarize(d, engine="cachesim")
    S = phi.summarize(sim_frame(d), engine="cachesim")
    S2 = phi.summarize(sim_side_frame(d), engine="cachesim")
    e, e2 = phi.compare_summaries(R, S), phi.compare_summaries(R, S2)
    lvl = pd.DataFrame({"real": {k: R["scalars"][k] for k in R["scalars"] if k.startswith("hit_")},
                        "simulated": {k: S["scalars"][k] for k in S["scalars"] if k.startswith("hit_")},
                        "sim_side": {k: S2["scalars"][k] for k in S2["scalars"] if k.startswith("hit_")}})
    lvl["error_simulated"] = (lvl["real"] - lvl["simulated"]).abs()
    lvl["error_sim_side"] = (lvl["real"] - lvl["sim_side"]).abs()
    for k in ("hit_by_pos", "hit_vs_gap", "f_cacheable_share", "kv_ttl5", "kv_session"):
        lvl.loc[k] = [np.nan, np.nan, np.nan, e[k], e2[k]]
    bypos = pd.DataFrame({"real": R["hit_by_pos"], "simulated": S["hit_by_pos"], "sim_side": S2["hit_by_pos"]},
                         index=[f"pos{i}" for i in range(1, phi.MAX_POS + 1)])
    bygap = pd.DataFrame({"real": R["hit_vs_gap"], "simulated": S["hit_vs_gap"], "sim_side": S2["hit_vs_gap"]},
                         index=phi.GAP_LABELS)
    # where the simulated chain loses its hits: by call type
    Ps = F.extract_patterns(sim_frame(d))
    P["sim_shared"] = Ps["shared"].to_numpy()
    loss = P.groupby("typ").agg(calls=("n", "size"), blocks=("n", "sum"), real_hit=("shared", "sum"),
                                sim_hit=("sim_shared", "sum"))
    loss["real_minus_sim_pct_of_all_blocks"] = 100 * (loss["real_hit"] - loss["sim_hit"]) / P["n"].sum()
    loss.index = [F.TYPE_NAMES[i] for i in loss.index]
    # the grow call right after a side call
    prev_side = (P["typ"].shift() == F.SIDE) & (P["local"] > 0)
    a = P[prev_side & (P["typ"] != F.SIDE)]
    info["main_call_after_side"] = {"calls": int(len(a)), "real_hit_share": float(a["shared"].sum() / a["n"].sum()),
                                    "sim_hit_share": float(a["sim_shared"].sum() / a["n"].sum()),
                                    "lost_pct_of_all_blocks": float(100 * (a["shared"] - a["sim_shared"]).sum() / P["n"].sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    cls.to_csv(OUT / "char_classes.csv", index=False)
    typ.to_csv(OUT / "char_types.csv", index=False)
    lvl.to_csv(OUT / "char_level2.csv")
    loss.to_csv(OUT / "char_sim_loss_by_type.csv")
    bypos.to_csv(OUT / "char_hit_by_pos.csv")
    bygap.to_csv(OUT / "char_hit_vs_gap.csv")
    import yaml
    (OUT / "characterization.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
    for t in (cls.round(3), typ.round(3), lvl.round(4), loss.round(3), bypos.round(3), bygap.round(3)):
        log(t.to_string())
    log(yaml.safe_dump(info, sort_keys=False))
    return info


# ------------------------------------------------------------------------------ holdout
def _variants():
    return {
        "matched": dict(force="matched"),                    # always the transplant (no fallback)
        "default": dict(),                                   # with the fallback thresholds
        "random": dict(force="random"),
        "position": dict(force="matched", align="position"),
        "nearest1": dict(force="matched", k=1),
    }


def holdout(df: pd.DataFrame, splits=SPLITS, seeds=SEEDS, log=print):
    rows, sess_rows, prov_rows = [], [], []
    P_all = F.extract_patterns(sort_frame(df))
    for sp in splits:
        tic = time.time()
        train, test = split_roots(df, sp)
        test = sort_frame(test)
        pool = F.build_pool(train, patterns=P_all)
        R = phi.summarize(test, engine="cachesim")
        T = phi.summarize(train, engine="cachesim")
        true_s = session_hits(test)
        rs_true = root_scope(test)
        log(f"[split {sp}] pool {len(pool)} sessions; held-out {test['session_id'].nunique()} sessions, "
            f"{len(test)} calls ({time.time() - tic:.0f}s)")

        def score(name, seed, frame, prov=None):
            S = phi.summarize(frame, engine="cachesim")
            e = phi.compare_summaries(R, S)
            e = {k: e[k] for k in L2}
            rs = root_scope(frame)
            e.update({k: abs(rs[k] - rs_true[k]) for k in rs})
            h = session_hits(frame)
            e["paired_cacheable_mae"] = float((h["share"] - true_s["share"]).abs().mean())
            e["paired_hit_tokens_err"] = float((h["hit"] - true_s["hit"]).abs().sum() / true_s["blocks"].sum())
            for k, v in e.items():
                rows.append({"variant": name, "split": sp, "seed": seed, "metric": k, "value": v})
            for k in ("unbounded", "ttl5", "lru"):
                rows.append({"variant": name, "split": sp, "seed": seed, "metric": f"level_hit_{k}",
                             "value": S["scalars"][f"hit_{k}"]})
            x = h[["share", "hit"]].rename(columns={"share": "share_fill", "hit": "hit_fill"}).join(
                true_s[["share", "hit", "blocks", "is_child", "calls"]])
            x.insert(0, "variant", name)
            x.insert(1, "split", sp)
            x.insert(2, "seed", seed)
            if prov is not None:
                x = x.join(prov.set_index("session_id")[["fill", "fill_reason", "pool_id", "distance", "stretch",
                                                         "fill_default_calls"]])
            sess_rows.append(x.reset_index())
            log(f"  {name:<10} seed={seed} hit_unb err {e['hit_unbounded']:.4f} ttl5 {e['hit_ttl5']:.4f} "
                f"paired {e['paired_cacheable_mae']:.4f} ({time.time() - tic:.0f}s)")

        e = phi.compare_summaries(R, T)
        rs_tr = root_scope(train)
        for s in seeds:
            for k in L2:
                rows.append({"variant": "floor", "split": sp, "seed": s, "metric": k, "value": e[k]})
            for k in rs_tr:
                rows.append({"variant": "floor", "split": sp, "seed": s, "metric": k, "value": abs(rs_tr[k] - rs_true[k])})
            for k in ("unbounded", "ttl5", "lru"):
                rows.append({"variant": "true", "split": sp, "seed": s, "metric": f"level_hit_{k}",
                             "value": R["scalars"][f"hit_{k}"]})
        del T
        sim = sim_frame(test)
        ss = sim_side_frame(test)
        score("simulated", seeds[0], sim)     # deterministic; repeated so every variant has the same rows
        score("sim_side", seeds[0], ss)
        dup = [r for r in rows if r["variant"] in ("simulated", "sim_side") and r["split"] == sp]
        rows += [{**r, "seed": s} for r in dup for s in seeds[1:]]
        del sim, ss
        skel = skeletons(test)
        for name, kw in _variants().items():
            for s in seeds:
                filled = F.fill_sessions(skel, pool, np.random.default_rng([sp, s]), **kw)
                prov = F.provenance_table(filled)
                score(name, s, with_hashes(test, filled), prov)
                del filled
    long = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUT / "holdout_metrics.csv", index=False)
    pd.concat(sess_rows, ignore_index=True).to_csv(OUT / "holdout_sessions.csv", index=False)
    tab = holdout_table(long)
    tab.to_csv(OUT / "holdout_table.csv")
    log(tab.round(4).to_string())
    return long


def holdout_table(long: pd.DataFrame) -> pd.DataFrame:
    """Mean error per metric and variant; floor sd over splits; verdicts by the decision rule."""
    m = long[~long["metric"].str.startswith("level_")]
    t = m.pivot_table(index="metric", columns="variant", values="value", aggfunc="mean")
    fl = m[m.variant == "floor"].groupby(["metric", "split"])["value"].mean().groupby("metric").std()
    t["floor_sd"] = fl
    order = [c for c in ("floor", "floor_sd", "matched", "default", "nearest1", "random", "position", "simulated",
                         "sim_side") if c in t]
    t = t[order]
    for v in ("matched", "default", "simulated"):
        if v in t:
            t[f"{v}_in_floor"] = np.where(t["floor"].notna(), t[v] <= t["floor"] + t["floor_sd"].fillna(0), np.nan)
    return t


# -------------------------------------------------------------------------------- sweep
def sweep(df: pd.DataFrame, split: int = 0, log=print):
    """Per-session error of the transplant as a function of match distance (partner = the r-th
    nearest pool session) and of stretch (partner = nearest pool session, on the features other
    than calls, whose call count is about K / s)."""
    train, test = split_roots(df, split)
    test = sort_frame(test)
    pool = F.build_pool(train)
    skel = skeletons(test)
    true_s = session_hits(test)
    sim_s = session_hits(sim_frame(test))
    kids = {}
    for s in skel:
        if s.parent_id is not None:
            kids[s.parent_id] = True
    out = []
    feats_noc = tuple(f for f in pool.features if f != "calls")

    def run(tag, value, partners, **kw):
        filled = F.fill_sessions(skel, pool, np.random.default_rng(0), force="matched", partners=partners, **kw)
        h = session_hits(with_hashes(test, filled))
        prov = F.provenance_table(filled).set_index("session_id")
        x = pd.DataFrame({"sweep": tag, "value": value, "share_true": true_s["share"], "share_fill": h["share"],
                          "share_sim": sim_s["share"], "hit_true": true_s["hit"], "hit_fill": h["hit"],
                          "hit_sim": sim_s["hit"], "blocks": true_s["blocks"], "is_child": true_s["is_child"],
                          "calls": true_s["calls"]}).join(prov[["distance", "stretch", "pool_id"]])
        x = x[x.index.isin(partners)]
        out.append(x.reset_index())
        log(f"  {tag}={value}: n={len(x)} paired err fill {(x.share_fill - x.share_true).abs().mean():.4f} "
            f"sim {(x.share_sim - x.share_true).abs().mean():.4f} median dist {x.distance.median():.2f} "
            f"median stretch {x.stretch.median():.2f}")

    for r in (1, 3, 10, 30, 100, 250):
        partners = {}
        for s in skel:
            ch = s.parent_id is not None
            idx, dist = pool.distances(F.skeleton_features(s, kids.get(s.id, False), pool.side_tokens), ch)
            if len(idx) >= r:
                partners[s.id] = pool.entries[idx[np.argsort(dist)[r - 1]]].id
        run("rank", r, partners)
    for st in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16):
        partners = {}
        for s in skel:
            ch = s.parent_id is not None
            idx, dist = pool.distances(F.skeleton_features(s, kids.get(s.id, False), pool.side_tokens), ch, feats_noc)
            J = np.array([len(pool.entries[i].n) for i in idx])
            ok = np.abs(np.log2(len(s.calls) / J / st)) <= 0.5
            if ok.any():
                partners[s.id] = pool.entries[idx[ok][np.argmin(dist[ok])]].id
        run("stretch", st, partners)
        if st > 1:
            run("stretch_replicate", st, partners, stretch_mode="replicate")
    res = pd.concat(out, ignore_index=True)
    res.to_csv(OUT / "sweep_sessions.csv", index=False)
    log(sweep_tables(res))
    return res


def sweep_tables(res: pd.DataFrame) -> str:
    res = res.assign(err_fill=(res.share_fill - res.share_true).abs(), err_sim=(res.share_sim - res.share_true).abs(),
                     dh_fill=(res.hit_fill - res.hit_true), dh_sim=(res.hit_sim - res.hit_true))

    def agg(g):
        b = g["blocks"].sum()
        return pd.Series({"sessions": len(g), "paired_err_fill": g.err_fill.mean(), "paired_err_sim": g.err_sim.mean(),
                          "fill_better_share": (g.err_fill < g.err_sim).mean(),
                          "fill_worse_share": (g.err_fill > g.err_sim).mean(),
                          "abs_tok_err_fill": g.dh_fill.abs().sum() / b, "abs_tok_err_sim": g.dh_sim.abs().sum() / b,
                          "bias_fill": g.dh_fill.sum() / b, "bias_sim": g.dh_sim.sum() / b})
    txt = []
    a = res[res.sweep == "rank"].groupby(["is_child", "value"]).apply(agg)
    b = res[res.sweep.str.startswith("stretch")].groupby(["is_child", "sweep", "value"]).apply(agg)
    r = res[res.sweep == "rank"].copy()
    r["dist_bin"] = pd.cut(r["distance"], [0, .25, .5, .75, 1, 1.5, 2, 3, 99])
    c = r.groupby(["is_child", "dist_bin"], observed=True).apply(agg)
    s = res[res.sweep != "stretch_replicate"].copy()
    s["stretch_bin"] = pd.cut(np.log2(s["stretch"]), [-99, -3.5, -2.5, -1.5, -.5, .5, 1.5, 2.5, 3.5, 99],
                              labels=["<1/11", "1/8", "1/4", "1/2", "1", "2", "4", "8", ">11"])
    d = s.groupby(["is_child", "stretch_bin"], observed=True).apply(agg)
    for name, t in (("by neighbour rank", a), ("by imposed stretch", b), ("by distance bin (rank sweep)", c),
                    ("by realized stretch bin (all sweeps)", d)):
        t.to_csv(OUT / f"sweep_{name.split(' (')[0].replace(' ', '_')}.csv")
        txt.append(f"--- {name}\n{t.round(4).to_string()}")
    return "\n".join(txt)


# ----------------------------------------------------------------------------- tracelab
def tracelab(weka: pd.DataFrame, max_blocks: float = 4e7, log=print, max_sessions: int | None = None, seed: int = 0):
    """Fill TraceLab-shaped skeletons (real TraceLab sessions, sizes and gaps only) from the full
    Weka pool and compare the simulated-cache hit ratio with the provider's reported cache reads."""
    pool = F.build_pool(weka)
    del weka
    tl = sort_frame(load("tracelab"))
    if max_sessions:
        ids = tl["session_id"].unique()
        keep = set(np.random.default_rng(seed).choice(ids, min(max_sessions, len(ids)), replace=False))
        tl = sort_frame(tl[tl["session_id"].isin(keep)])
    d = phi.prep(tl)                      # same row order as tl
    assert (d["session_id"].to_numpy() == tl["session_id"].to_numpy()).all()
    inn = d["in_tokens"].to_numpy(float)
    n = len(d)
    H = {k: np.zeros(n) for k in ("fill_unb", "fill_ttl5", "fill_ttl60", "match_unb", "match_ttl5", "match_ttl60")}
    closed = phi.cache_hits(d, "closed", lru=False)
    H["sim_unb"], H["sim_ttl5"], H["sim_ttl60"] = closed["unbounded"], closed["ttl5"], closed["ttl60"]
    H["reported"] = np.minimum(np.nan_to_num(d["cached_tokens_reported"].to_numpy(float)), inn)
    # chunks of whole sessions
    sid = tl["session_id"].to_numpy()
    first = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    ends = np.r_[first[1:], n]
    blocks = np.add.reduceat(np.ceil(inn / 64), first)
    prov = []
    a = 0
    tic = time.time()
    ns = 1
    while a < len(first):
        b, tot = a, 0.0
        while b < len(first) and (b == a or tot + blocks[b] <= max_blocks):
            tot += blocks[b]
            b += 1
        lo, hi = first[a], ends[b - 1]
        part = tl.iloc[lo:hi].reset_index(drop=True)
        skel = skeletons(part, size_only_new=True)
        for key, kw in (("fill", {}), ("match", {"force": "matched"})):
            filled = F.fill_sessions(skel, pool, np.random.default_rng([seed, a]), namespace_start=ns, **kw)
            fr = with_hashes(part, filled)
            H[f"{key}_unb"][lo:hi] = cachesim.simulate(fr, mode="infinite", scope="session")["hit_tokens"].to_numpy()
            H[f"{key}_ttl5"][lo:hi] = cachesim.simulate(fr, mode="ttl", ttl_s=300.0, scope="session")["hit_tokens"].to_numpy()
            H[f"{key}_ttl60"][lo:hi] = cachesim.simulate(fr, mode="ttl", ttl_s=3600.0, scope="session")["hit_tokens"].to_numpy()
            if key == "fill":
                prov.append(F.provenance_table(filled))
            del filled, fr
        ns += b - a
        log(f"  sessions {a}..{b} of {len(first)} ({time.time() - tic:.0f}s)")
        a = b
    prov = pd.concat(prov, ignore_index=True)
    prov.to_csv(OUT / "tracelab_provenance.csv", index=False)
    path = prov.set_index("session_id")["fill"].reindex(sid).to_numpy()
    rows, pos_t, gap_t = [], {}, {}
    for k, h in H.items():
        rows.append({"chain": k, "hit_all": h.sum() / inn.sum(),
                     "hit_matched_sessions": h[path == "matched"].sum() / max(inn[path == "matched"].sum(), 1),
                     "hit_simulated_sessions": h[path == "simulated"].sum() / max(inn[path == "simulated"].sum(), 1)})
        pos_t[k] = phi._hit_by_position(d, h)
        gap_t[k] = phi._hit_vs_gap(d, h)
    m = path == "matched"
    dm = d[m]
    pos_m = pd.DataFrame({k: phi._hit_by_position(dm, h[m]) for k, h in H.items()},
                         index=[f"pos{i}" for i in range(1, phi.MAX_POS + 1)])
    gap_m = pd.DataFrame({k: phi._hit_vs_gap(dm, h[m]) for k, h in H.items()}, index=phi.GAP_LABELS)
    overall = pd.DataFrame(rows).set_index("chain")
    pos = pd.DataFrame(pos_t, index=[f"pos{i}" for i in range(1, phi.MAX_POS + 1)])
    gap = pd.DataFrame(gap_t, index=phi.GAP_LABELS)
    mae = pd.DataFrame({"by_pos_mae_vs_reported": {k: phi._mae(pos["reported"].to_numpy(), pos[k].to_numpy()) for k in H},
                        "by_gap_mae_vs_reported": {k: phi._mae(gap["reported"].to_numpy(), gap[k].to_numpy()) for k in H},
                        "by_pos_mae_matched_sessions": {k: phi._mae(pos_m["reported"].to_numpy(), pos_m[k].to_numpy()) for k in H},
                        "by_gap_mae_matched_sessions": {k: phi._mae(gap_m["reported"].to_numpy(), gap_m[k].to_numpy()) for k in H}})
    overall = overall.join(mae)
    overall.to_csv(OUT / "tracelab_overall.csv")
    pos.to_csv(OUT / "tracelab_hit_by_pos.csv")
    gap.to_csv(OUT / "tracelab_hit_vs_gap.csv")
    pos_m.to_csv(OUT / "tracelab_hit_by_pos_matched.csv")
    gap_m.to_csv(OUT / "tracelab_hit_vs_gap_matched.csv")
    share = prov.groupby("fill_reason").agg(sessions=("calls", "size"), calls=("calls", "sum"))
    share.to_csv(OUT / "tracelab_paths.csv")
    for t in (share, overall.round(4), pos.round(3), gap.round(3), pos_m.round(3), gap_m.round(3),
              prov[["distance", "stretch"]].describe().round(3)):
        log(t.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["characterize", "holdout", "sweep", "tracelab", "all"])
    ap.add_argument("--max-sessions", type=int, default=None, help="tracelab: subsample sessions")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load("weka_full")
    if a.stage in ("characterize", "all"):
        characterize(df)
    if a.stage in ("holdout", "all"):
        holdout(df)
    if a.stage in ("sweep", "all"):
        sweep(df)
    if a.stage in ("tracelab", "all"):
        tracelab(df, max_sessions=a.max_sessions)


if __name__ == "__main__":
    main()
