"""Tests for agentgen.sessions.generate (the integrated generator) on small synthetic data."""
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import pandas as pd
import pytest

from agentgen.sessions import fill as F
from agentgen.sessions import generate as G
from agentgen.sessions import phi
from agentgen.sessions.types import Call, to_unified

SIDE_BLOCKS = 37          # 2,368 tokens: a side call


def structure_frame(n_roots=60, seed=0) -> pd.DataFrame:
    """A small Weka-like trace: roots with a growing main chain, a leading side call (70%), side
    calls running next to main calls, and (every other root) batches of children whose first
    prompts share 350 blocks. Real hash ids, parent links, a root clock."""
    rng = np.random.default_rng(seed)
    rows = []

    def add(sid, parent, i, t, t0, ids, lat, out):
        rows.append(dict(source="synth", client_id=None, session_id=sid, parent_session_id=parent, req_idx=i,
                         turn_idx=np.nan, kind="subagent" if parent and i == 0 else "unknown", t_rel=float(t),
                         t_root_rel=float(t0 + t), in_tokens=64 * len(ids), new_tokens=np.nan, out_tokens=int(out),
                         latency_s=float(lat), hash_ids=np.asarray(ids, dtype=np.int64), block_size=64,
                         tool_names=None, model="claude-x"))

    for r in range(n_roots):
        rid, nxt = f"root{r:03d}", r * 10_000_000
        n = int(rng.integers(8, 40))
        t, i = 0.0, 0
        if rng.random() < 0.7:
            add(rid, None, i, t, 0.0, range(nxt, nxt + 5), 1.0, 20)
            nxt, i, t = nxt + 5, i + 1, 1.5
        chain = list(range(nxt, nxt + 300))
        nxt += 300
        ends = []
        for k in range(n):
            g = int(rng.integers(1, 20))
            chain = chain + list(range(nxt, nxt + g))
            nxt += g
            add(rid, None, i, t, 0.0, chain, 2.0, rng.integers(50, 500))
            i += 1
            ends.append(t + 2.0)
            if rng.random() < 0.1:                       # a side call that starts while the main call runs
                add(rid, None, i, t + 0.5, 0.0, range(nxt, nxt + SIDE_BLOCKS), 3.0, 200)
                nxt, i = nxt + SIDE_BLOCKS, i + 1
            t += 2.0 + float(rng.exponential(5.0)) + (40.0 if rng.random() < 0.1 else 0.0)
        if r % 2:
            common = list(range(nxt, nxt + 350))
            nxt += 350
            for e, k in enumerate(rng.choice(n - 1, size=int(rng.integers(1, 4)), replace=False)):
                for j in range(int(rng.integers(1, 4))):
                    cid = f"{rid}/e{e}c{j}"
                    c = common + list(range(nxt, nxt + 50))
                    nxt += 50
                    t0 = ends[k] + 0.5 + 0.3 * j
                    for q in range(int(rng.integers(3, 12))):
                        g = int(rng.integers(1, 30))
                        c = c + list(range(nxt, nxt + g))
                        nxt += g
                        add(cid, rid, q, 1.5 * q, t0, c, 1.0, rng.integers(20, 300))
    d = pd.DataFrame(rows)
    end = d["t_rel"] + d["latency_s"]
    d["gap_before_s"] = d["t_rel"] - end.groupby(d["session_id"]).shift(1)
    return d


@pytest.fixture(scope="module")
def frame():
    return structure_frame()


@pytest.fixture(scope="module")
def model(frame):
    return G.fit(frame, pool_df=frame)


@pytest.fixture(scope="module")
def trees(model):
    return G.generate_sessions(model, 40, seed=3)


def _starts(s):
    return F.session_clock(s)


def _is_side(s):
    return F.call_types(F.n_blocks([c.in_tokens for c in s.calls])) == F.SIDE


# ------------------------------------------------------------------------------ side calls
def test_split_side_removes_side_calls_and_rebuilds_gaps(frame):
    main, full, side = G.split_side(frame)
    assert len(main) == len(full) - side.sum() and side.sum() > 0
    assert (main["in_tokens"] >= 300 * 64).all() and (full["in_tokens"][side] <= SIDE_BLOCKS * 64).all()
    for _, g in main.groupby("session_id"):
        assert list(g["req_idx"]) == list(range(len(g)))
        t, lat = g["t_rel"].to_numpy(), g["latency_s"].to_numpy()
        assert np.allclose(g["gap_before_s"].to_numpy()[1:], t[1:] - (t[:-1] + lat[:-1]))
    assert split_counts(main) == split_counts(full[~side])


def split_counts(d):
    return d.groupby("session_id").size().to_dict()


def test_side_overlay_keeps_the_main_clock(model):
    rng = np.random.default_rng(0)
    did = next(i for i in model.side.roots if (model.side.entries[i]["after"] == 0).any()
               and (model.side.entries[i]["after"] > 0).any())
    J = model.side.entries[did]["n_main"]
    calls = [Call(idx=k, kind="unknown", gap_before_s=0.0 if k == 0 else 4.0, latency_s=2.0, in_tokens=30_000 + 500 * k,
                  new_tokens=500, out_tokens=10, hash_ids=None, tool_category=None) for k in range(J)]
    out, info = model.side.overlay(calls, rng, prefer=did)
    assert info["donor"] == did and info["n"] == len(model.side.entries[did]["after"]) == len(out) - J
    s = type("S", (), {"calls": out})()
    t = F.session_clock(s)
    main = [k for k, c in enumerate(out) if c.in_tokens >= 30_000]
    assert out[0].in_tokens < 8000 and [c.idx for c in out] == list(range(len(out)))
    assert np.allclose(np.diff(t[main]), 6.0)                 # main calls keep their spacing
    assert (np.diff(t) >= -1e-9).all()                        # list order = start order
    assert min(c.gap_before_s for c in out[1:]) < 0           # a side call overlaps its main call
    assert model.side.overlay([], rng)[0] == []


# ------------------------------------------------------------------------- skeleton only
def test_skeleton_fit_is_unchanged(frame):
    roots = frame[frame["parent_session_id"].isna()]
    m = G.fit(roots)
    assert m.profile == "skeleton" and m.pool is None and m.fanout is None and m.side is None
    out = G.generate_sessions(m, 12, seed=1)
    assert len(out) == 12 and all(s.parent_id is None and s.provenance["fill"] is None for s in out)
    assert all(c.hash_ids is None and not c.spawns for s in out for c in s.calls)
    with pytest.raises(ValueError):
        G.generate_sessions(m, 2, fanout=True)
    with pytest.raises(ValueError):
        G.generate_sessions(m, 2, fill="matched")
    assert len(G.generate_sessions(m, 3, fill="simulated")[0].calls[0].hash_ids) > 0


# ------------------------------------------------------------------------- complete trees
def test_tree_structure(model, trees):
    assert model.profile == "native" and model.meta["n_train_sessions"] == 60
    roots = [s for s in trees if s.parent_id is None]
    kids = [s for s in trees if s.parent_id is not None]
    assert len(roots) == 40 and len(kids) > 0
    by_id = {s.id: s for s in trees}
    assert len(by_id) == len(trees)
    listed = [cid for r in roots for c in r.calls for cid in c.spawns]
    assert sorted(listed) == sorted(k.id for k in kids)                  # every child is spawned exactly once
    order = [s.id for s in trees]
    for k in kids:
        p = by_id[k.parent_id]
        assert p.parent_id is None and k.start_offset_s >= 0 and not any(c.spawns for c in k.calls)
        assert order.index(k.id) > order.index(p.id) and k.calls[0].kind == "subagent"
        j = next(i for i, c in enumerate(p.calls) if k.id in c.spawns)
        assert j == k.provenance["fanout"]["spawn_call"] and not _is_side(p)[j]
        assert k.start_offset_s >= _starts(p)[j] - 1e-6                  # never before its spawning call starts
    for r in roots:
        n = sum(len(c.spawns) for c in r.calls)
        assert r.features["children"] == n == r.provenance["fanout"]["children"]
        assert (r.features["max_live_children"] >= 1) == (n >= 1)


def test_hash_ids_and_namespaces(trees):
    ns = {}
    for s in trees:
        for c in s.calls:
            assert c.hash_ids is not None and len(c.hash_ids) == -(-c.in_tokens // 64)
            assert len({int(h) >> 32 for h in c.hash_ids}) <= 1
        root = s.parent_id or s.id
        ns.setdefault(root, set()).update(int(c.hash_ids[0]) >> 32 for c in s.calls if len(c.hash_ids))
        assert s.provenance["fill"] in ("matched", "simulated") and s.provenance["namespace"] in ns[root]
    assert all(len(v) == 1 for v in ns.values())                          # a tree has one namespace
    assert len({next(iter(v)) for v in ns.values()}) == len(ns)           # and no two trees share one
    # children of a root share a prefix with a sibling, as the pool's children do
    kids = [s for s in trees if s.parent_id is not None and s.provenance["fill"] == "matched"]
    shared = 0
    for k in kids:
        sib = [o for o in kids if o.parent_id == k.parent_id and o is not k]
        first = set(k.calls[0].hash_ids[:300].tolist())
        shared += any(first & set(o.calls[0].hash_ids[:300].tolist()) for o in sib)
    assert shared > 0.3 * len(kids)


def test_provenance_and_unified_frame(model, trees):
    train_ids = set(model.features["session_id"]) | set(model.child.feats["session_id"])
    pool_ids = {e.id for e in model.pool.entries}
    for s in trees:
        p = s.provenance
        assert p["profile"] == "native" and p["row"] in train_ids and "side" in p
        assert {"fill", "fill_reason", "pool_id", "distance", "stretch", "namespace"} <= set(p)
        assert p["pool_id"] is None or p["pool_id"] in pool_ids
        if s.parent_id is None:
            assert {"on", "bucket", "cond", "children", "events"} <= set(p["fanout"])
        else:
            assert {"event", "rank", "batch_size", "join", "bucket"} <= set(p["fanout"]) and "spec" in p
    df = to_unified(trees)                                                # passes schema.validate
    assert df["hash_ids"].notna().all() and df["parent_session_id"].notna().sum() > 0
    S = phi.summarize(df, lru=False)
    assert S["scalars"]["has_parents"] and 0 < S["scalars"]["spawn_share"] < 1
    assert S["scalars"]["side_call_share"] > 0 and S["scalars"]["hit_root_unbounded"] > 0.5
    f = S["feats"].set_index("session_id")
    for s in trees:                                                       # start offsets survive the round trip
        if s.parent_id is None:
            assert f.at[s.id, "children"] == s.features["children"]


def test_partner_has_a_pattern_for_the_skeleton_types(model, trees):
    """fill="matched" prefers near pool sessions that contain the call types of the skeleton."""
    def uncovered(sessions):
        n = 0
        for s in sessions:
            if s.provenance["pool_id"] is not None:
                have = set(model.pool.entry(s.provenance["pool_id"]).typ.tolist())
                n += sum(t not in have for t in F.call_types(F.n_blocks([c.in_tokens for c in s.calls])))
        return n
    near = G.generate_sessions(model, 40, seed=3, fill="nearest")
    assert uncovered(trees) <= uncovered(near)
    assert sum(s.provenance["fill_default_calls"] for s in trees) <= sum(s.provenance["fill_default_calls"] for s in near)
    cfg = F.FillConfig(max_distance=-1.0)                   # nothing is admissible: every session falls back
    out = G.generate_sessions(model, 5, seed=3, fill_cfg=cfg)
    assert all(s.provenance["fill"] == "simulated" and s.provenance["fill_reason"] == "distance" for s in out)


def test_bursts_give_gaps_without_turn_labels(frame, model):
    """The structure trace has no turn labels: pseudo-turns from gaps let the call model produce
    gaps (without them every gap is 0 and the duration goes into latency); kinds stay unknown."""
    assert model.meta["burst_gap_s"] == G.BURST_GAP_S
    b = G.with_bursts(G.split_side(frame)[0], 30.0)
    g = b.groupby("session_id")
    assert (g["turn_idx"].first() == 0).all() and (g["turn_idx"].max() == g["gap_before_s"].apply(lambda x: (x > 30).sum())).all()
    assert G.with_bursts(frame, None) is frame
    out = G.generate_sessions(model, 30, seed=1, fill=False)
    gaps = np.array([c.gap_before_s for s in out for c in s.calls[1:]])
    assert np.median(gaps) > 0.1 and (gaps > 30).mean() > 0.01
    assert {c.kind for s in out for c in s.calls} <= {"unknown", "subagent"}
    lat = np.array([c.latency_s for s in out if s.parent_id is None for c in s.calls])
    assert np.median(lat) < 5.0                               # real latency is 1-3 s


def test_joined_events_delay_the_parent(model):
    out = G.generate_sessions(model, 60, seed=5, fill=False)
    by_id = {s.id: s for s in out}
    checked = 0
    for k in (s for s in out if s.parent_id is not None):
        p = by_id[k.parent_id]
        j = k.provenance["fanout"]["spawn_call"]
        if k.provenance["fanout"]["join"] and j + 1 < len(p.calls):
            t = F.session_clock(k)
            end = k.start_offset_s + max(t[i] + k.calls[i].latency_s for i in range(len(t)))
            assert _starts(p)[j + 1] >= end - 1e-6
            checked += 1
    assert checked > 0


def test_stage_switches(model):
    base = dict(seed=7)
    no_fan = G.generate_sessions(model, 30, fanout=False, **base)
    assert len(no_fan) == 30 and all(s.provenance["fanout"] == {"on": False} for s in no_fan)
    assert all(c.hash_ids is not None for s in no_fan for c in s.calls)
    no_fill = G.generate_sessions(model, 30, fill=False, **base)
    assert any(s.parent_id for s in no_fill) and all(c.hash_ids is None for s in no_fill for c in s.calls)
    assert all(s.provenance["fill"] is None for s in no_fill)
    sim = G.generate_sessions(model, 30, fill="simulated", **base)
    assert all(s.provenance["fill"] == "simulated" for s in sim)
    rnd = G.generate_sessions(model, 30, fill="random", **base)
    assert all(s.provenance["fill_reason"] == "random" for s in rnd)
    near = G.generate_sessions(model, 30, fill="nearest", **base)
    assert all(s.provenance["fill"] in ("matched", "simulated") for s in near)
    no_side = G.generate_sessions(model, 30, side=False, fanout=False, fill=False, **base)
    assert not any(_is_side(s).any() for s in no_side)
    with_side = G.generate_sessions(model, 30, fanout=False, fill=False, **base)
    assert sum(_is_side(s).sum() for s in with_side) > 0
    assert len(no_side[0].calls) == int((~_is_side(with_side[0])).sum())        # the main chain is not changed
    skel = G.generate_sessions(model, 30, side=False, fanout=False, fill=False, **base)
    assert all("profile" not in s.provenance for s in skel)
    for cond in ("model", "spawn", "count", "exact"):
        out = G.generate_sessions(model, 30, fanout_cond=cond, fill=False, **base)
        assert all(s.provenance["fanout"]["cond"] == cond for s in out if s.parent_id is None)
    out = G.generate_sessions(model, 30, fanout_cond="spawn", fill=False, **base)
    x = model.sampler.sample(30, np.random.default_rng(7))
    assert [s.features["children"] > 0 for s in out if s.parent_id is None] == list(x["children"] > 0)
    out = G.generate_sessions(model, 30, fanout_cond="exact", fill=False, **base)      # the sampled count, exactly
    assert [s.features["children"] for s in out if s.parent_id is None] == [float(round(v)) for v in x["children"]]
    out = G.generate_sessions(model, 30, fill=False, **base)              # default: the fan-out model decides
    assert all(s.provenance["fanout"]["cond"] == "model" for s in out if s.parent_id is None)
    with pytest.raises(ValueError):
        G.generate_sessions(model, 2, fill="nope")
    with pytest.raises(ValueError):
        G.generate_sessions(model, 2, fanout_cond="nope")


def test_prompts_stay_within_the_trace_maximum(model):
    """Native profile: a call sequence that exceeds the largest training prompt is redrawn."""
    import copy
    free = G.generate_sessions(model, 60, seed=9, fanout=False, fill=False, max_prompt=False)
    top = sorted(max(c.in_tokens for c in s.calls) for s in free)
    m2 = copy.copy(model)
    m2.meta = {**model.meta, "max_prompt": float(top[len(top) // 2])}      # a cap that half of the roots exceed
    capped = G.generate_sessions(m2, 60, seed=9, fanout=False, fill=False)
    over = sum(max(c.in_tokens for c in s.calls) > m2.meta["max_prompt"] for s in capped)
    assert over < sum(t > m2.meta["max_prompt"] for t in top) and sum(s.provenance["prompt_redraws"] for s in capped) > 0
    assert all(s.provenance["prompt_redraws"] == 0 for s in free)
    assert max(c.in_tokens for s in G.generate_sessions(model, 60, seed=9, fill=False) for c in s.calls)         <= max(model.meta["max_prompt"], top[-1])


def test_seeded_and_inputs_untouched(model):
    a = to_unified(G.generate_sessions(model, 15, seed=11), validate=False)
    b = to_unified(G.generate_sessions(model, 15, seed=11), validate=False)
    c = to_unified(G.generate_sessions(model, 15, seed=12), validate=False)
    assert a["in_tokens"].tolist() == b["in_tokens"].tolist() and a["t_root_rel"].tolist() == b["t_root_rel"].tolist()
    assert all(np.array_equal(x, y) for x, y in zip(a["hash_ids"], b["hash_ids"]))
    assert a["in_tokens"].tolist() != c["in_tokens"].tolist()
    ns = G.generate_sessions(model, 3, seed=11, namespace_start=50)
    assert {s.provenance["namespace"] for s in ns} == {50, 51, 52}


def test_steering_reaches_the_tree(model):
    out = G.generate_sessions(model, 30, cond="has_fanout", seed=2, fill=False, min_ess=0)
    roots = [s for s in out if s.parent_id is None]
    assert all(s.features["children"] >= 1 and s.provenance["cond"] for s in roots)
    assert all(s.provenance["fanout"]["cond"] == "count" for s in roots)   # steering: x_s decides the fan-out
    out = G.generate_sessions(model, 30, cond="children == 0", seed=2, fill=False, min_ess=0)
    assert len(out) == 30 and all(s.parent_id is None for s in out)


# ------------------------------------------------------------------------ transfer profile
def test_transfer_profile_defaults_and_switch(frame):
    """A skeleton trace without parent links or hash ids takes its structure stages from the pool
    trace: fill on by default, side calls and fan-out only on request."""
    main, _, _ = G.split_side(frame)
    skel = main[main["parent_session_id"].isna()].drop(columns=["hash_ids"]).copy()
    skel["turn_idx"] = skel["req_idx"] // 4
    skel["kind"] = np.where(skel["req_idx"] % 4 == 0, "user", "tool_result")
    skel["parent_session_id"] = None
    m = G.fit(skel, pool_df=frame)
    assert m.profile == "transfer" and m.pool is not None and m.fanout is not None and m.side is not None
    out = G.generate_sessions(m, 20, seed=0)
    assert len(out) == 20 and all(c.hash_ids is not None for s in out for c in s.calls)
    assert not any(_is_side(s).any() for s in out) and all(s.provenance["fanout"] == {"on": False} for s in out)
    assert all(s.calls[0].kind == "user" for s in out)
    fan = G.generate_sessions(m, 40, seed=0, fanout=True)
    roots = [s for s in fan if s.parent_id is None]
    assert len(roots) == 40 and len(fan) > 40
    assert all("A1" in s.provenance["fanout"]["assumption"] and s.provenance["fanout"]["cond"] == "model" for s in roots)
    anchored = G.generate_sessions(m, 40, seed=0, fanout=True, fanout_anchor="agent")
    assert len(anchored) == 40                               # no call has the agent tool category: nothing spawns
    side = G.generate_sessions(m, 20, seed=0, side=True)
    assert sum(_is_side(s).sum() for s in side) > 0
    only_pool = G.fit(skel, pool_df=frame, stages=("pool",))
    assert only_pool.fanout is None and only_pool.side is None and only_pool.pool is not None


def test_tree_survives_the_weka_writer(trees, tmp_path):
    """write_weka -> read_weka keeps the tree: sessions, parents, spawning calls, sizes, clock."""
    from agentgen.sessions import writers as W
    st = W.write_weka(trees, tmp_path / "gen.jsonl")
    assert st["roots"] == 40 and st["t_clamped"] == 0 and st["anchored_by_time"] == 0 and st["hash_len_mismatch"] == 0
    back = {s.id: s for s in W.read_weka(tmp_path / "gen.jsonl")}
    assert set(back) == {s.id for s in trees}
    for s in trees:
        b = back[s.id]
        assert b.parent_id == s.parent_id and abs(b.start_offset_s - s.start_offset_s) < 1e-5
        assert [c.in_tokens for c in b.calls] == [c.in_tokens for c in s.calls]
        assert [sorted(c.spawns) for c in b.calls] == [sorted(c.spawns) for c in s.calls]
        assert np.allclose(F.session_clock(b), F.session_clock(s), atol=1e-4)
