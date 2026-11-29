"""Tests for agentgen.sessions.fill on small hand-built data (no trace files needed)."""
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import pandas as pd
import pytest

from agentgen import cachesim
from agentgen.gen.common import attach_hash_ids
from agentgen.sessions import fill as F
from agentgen.sessions.types import Call, Session

# (blocks, ref, shared) per call
ROOT = [(5, -1, 0), (300, -1, 0), (320, 1, 300), (4, -1, 0), (340, 2, 320), (330, 4, 310), (360, 5, 330),
        (100, -1, 0), (120, 7, 100)]
CHILD1 = [(200, -1, 0), (220, 0, 200)]
CHILD2 = [(210, -1, 0), (230, 0, 210)]      # its first call shares 180 blocks with child 1


def _ids(spec, start):
    hs, nxt = [], start
    for n, ref, sh in spec:
        head = hs[ref][:sh] if sh else []
        hs.append(list(head) + list(range(nxt, nxt + n - sh)))
        nxt += n - sh
    return hs


def real_frame(prefix="A", scale=1.0, n_extra=0) -> pd.DataFrame:
    """One root tree with a side call, a resumed chain, a partial dip, a drop, and two children
    whose first prompts share 180 blocks. ``n_extra`` appends growing calls to the root."""
    root = list(ROOT)
    for i in range(n_extra):
        n, k = root[-1][0], len(root)
        root.append((n + 10, k - 1, n))
    root = [(max(int(n * scale), 1), r, min(int(s * scale), max(int(n * scale), 1))) for n, r, s in root]
    rows = []
    h = _ids(root, 0)
    for i, x in enumerate(h):
        rows.append(dict(session_id=prefix, parent_session_id=None, req_idx=i, t_rel=10.0 * i, t_root_rel=10.0 * i,
                         in_tokens=64 * len(x), out_tokens=10, latency_s=2.0, hash_ids=np.array(x)))
    h1 = _ids(CHILD1, 10_000)
    h2 = _ids(CHILD2, 20_000)
    h2 = [h1[1][:180] + x[180:] for x in h2]
    for name, hh, t0 in ((f"{prefix}/c1", h1, 25.0), (f"{prefix}/c2", h2, 45.0)):
        for i, x in enumerate(hh):
            rows.append(dict(session_id=name, parent_session_id=prefix, req_idx=i, t_rel=5.0 * i,
                             t_root_rel=t0 + 5.0 * i, in_tokens=64 * len(x), out_tokens=10, latency_s=1.0,
                             hash_ids=np.array(x)))
    d = pd.DataFrame(rows)
    d["block_size"] = 64
    d["gap_before_s"] = np.nan
    return d


def skeleton(df: pd.DataFrame, sid: str, new_id: str | None = None, parent: str | None = None) -> Session:
    g = df[df["session_id"] == sid].sort_values("req_idx")
    calls, prev_in, prev_end = [], 0, None
    for i, r in enumerate(g.itertuples()):
        new = r.in_tokens - prev_in if r.in_tokens >= prev_in else r.in_tokens
        gap = 0.0 if prev_end is None else r.t_rel - prev_end
        calls.append(Call(idx=i, kind="unknown", gap_before_s=gap, latency_s=r.latency_s, in_tokens=int(r.in_tokens),
                          new_tokens=int(new), out_tokens=10, hash_ids=None, tool_category=None))
        prev_in, prev_end = r.in_tokens, r.t_rel + r.latency_s
    off = float(g["t_root_rel"].iloc[0]) if g["parent_session_id"].iloc[0] is not None else 0.0
    return Session(id=new_id or sid, parent_id=parent if parent is not None else g["parent_session_id"].iloc[0],
                   start_offset_s=off, features={}, calls=calls)


def frame_of(sessions) -> pd.DataFrame:
    rows = []
    for s in sessions:
        t = F.session_clock(s)
        for i, c in enumerate(s.calls):
            rows.append(dict(session_id=s.id, parent_session_id=s.parent_id, req_idx=i, t_rel=t[i],
                             t_root_rel=s.start_offset_s + t[i], in_tokens=c.in_tokens, out_tokens=c.out_tokens,
                             latency_s=c.latency_s, hash_ids=np.asarray(c.hash_ids), block_size=64))
    return pd.DataFrame(rows)


def hits(df, scope="session"):
    return cachesim.simulate(df, mode="infinite", scope=scope)["hit_blocks"].to_numpy()


@pytest.fixture(scope="module")
def real():
    return real_frame("A")


@pytest.fixture(scope="module")
def pool(real):
    return F.build_pool(real)


# ------------------------------------------------------------------------- pattern / pool
def test_call_types():
    t = F.call_types([5, 300, 320, 4, 340, 330, 360, 100, 120])
    assert t.tolist() == [F.SIDE, F.FIRST, F.GROW, F.SIDE, F.GROW, F.DIP, F.GROW, F.DROP, F.GROW]
    # a one-off smaller prompt, then the main chain comes back: RESUME, referring to the high-water call
    assert F.call_types([300, 320, 200, 210, 340, 350]).tolist() == [F.FIRST, F.GROW, F.DIP, F.GROW, F.RESUME, F.GROW]
    assert F.call_types([1000, 995, 400]).tolist() == [F.FIRST, F.TRIM, F.DROP]
    # a small session keeps its main calls: the side limit is also relative to the largest prompt
    assert F.call_types([10, 12, 14]).tolist() == [F.FIRST, F.GROW, F.GROW]
    assert len(F.call_types([])) == 0


def test_extract_patterns_recovers_the_spec(real):
    P = F.extract_patterns(real)
    assert P["trie_ok"].all()
    a = P[P["session_id"] == "A"]
    assert list(zip(a["n"], a["ref"], a["shared"])) == ROOT
    c2 = P[P["session_id"] == "A/c2"]
    assert c2["shared"].tolist() == [0, 210]
    assert c2["xkind"].tolist() == [F.X_SIBLING, F.X_NONE] and c2["xshared"].tolist() == [180, 0]
    assert P[P["session_id"] == "A/c1"]["xkind"].tolist() == [0, 0]


def test_pool_stores_relative_pattern_not_ids(pool):
    assert len(pool) == 3
    e = pool.entry("A")
    assert not e.is_child and e.new.tolist() == [n - s for n, _, s in ROOT]
    assert e.rclass.tolist() == [-1, -1, 1, -1, 1, 1, 1, -1, 1]
    assert e.lag.tolist() == [0, 0, 1, 0, 1, 1, 1, 0, 1]        # in main calls: the side call does not count
    assert e.lag_calls.tolist() == [0, 0, 1, 0, 2, 1, 1, 0, 1]
    assert e.feats["has_children"] == 1.0 and e.feats["calls"] == 9
    assert pool.entry("A/c1").firstborn and not pool.entry("A/c2").firstborn
    assert pool.sib_share == pytest.approx(180 / 210)
    assert not hasattr(e, "hash_ids")


def test_replay_pattern_reproduces_real_hits(real, pool):
    rp = F.replay_pattern(pool.entries)
    d = real.sort_values(["session_id", "req_idx"]).reset_index(drop=True)
    d2 = d.copy()
    d2["hash_ids"] = [h for sid in sorted(rp) for h in rp[sid]]
    assert (hits(d) == hits(d2)).all()


# ------------------------------------------------------------------------------- matching
def test_match_samples_among_k_nearest():
    frames = [real_frame(f"P{i}", scale=1.0 + 0.4 * i, n_extra=3 * i) for i in range(8)]
    pool = F.build_pool(pd.concat(frames, ignore_index=True))
    sk = skeleton(frames[2], "P2", new_id="new")
    idx, dist = pool.distances(F.skeleton_features(sk, True), False)
    near3 = {pool.entries[i].id for i in idx[np.argsort(dist)[:3]]}
    assert pool.entries[idx[np.argmin(dist)]].id == "P2" and dist.min() == pytest.approx(0.0, abs=1e-9)
    rng = np.random.default_rng(0)
    got = [F.match(sk, pool, rng, k=3, has_children=True) for _ in range(60)]
    assert {g[0] for g in got} == near3                      # not always the closest
    assert all(d >= 0 for _, d in got)
    assert {F.match(sk, pool, rng, k=1, has_children=True)[0] for _ in range(5)} == {"P2"}
    child = skeleton(frames[0], "P0/c1")
    assert pool.entry(F.match(child, pool, rng)[0]).is_child  # children are matched among children
    assert F.match(sk, F.Pool([]), rng) == (None, float("inf"))


# ------------------------------------------------------------------------------ transplant
def test_self_transplant_is_exact(real, pool):
    """A skeleton filled from its own pattern has exactly the real hits, in session and root scope."""
    sk = [skeleton(real, s) for s in ("A", "A/c1", "A/c2")]
    out = F.fill_tree(sk[0], sk[1:], pool, np.random.default_rng(0), k=1)
    assert [s.provenance["pool_id"] for s in out] == ["A", "A/c1", "A/c2"]
    assert all(s.provenance["fill"] == "matched" and s.provenance["stretch"] == 1.0 for s in out)
    d = real.sort_values(["session_id", "req_idx"]).reset_index(drop=True)
    f = frame_of(out).sort_values(["session_id", "req_idx"]).reset_index(drop=True)
    assert (hits(d) == hits(f)).all()
    assert (hits(d, "root") == hits(f, "root")).all()
    assert all(c.hash_ids is None for s in sk for c in s.calls)       # inputs are not modified


@pytest.mark.parametrize("scale,n_extra", [(1.0, 0), (0.37, 0), (2.3, 14), (1.0, 40)])
def test_lengths_follow_the_skeleton(pool, scale, n_extra):
    other = real_frame("B", scale=scale, n_extra=n_extra)
    other.loc[other.index[::3], "in_tokens"] -= 17                    # sizes that are not multiples of 64
    sk = [skeleton(other, s) for s in ("B", "B/c1", "B/c2")]
    out = F.fill_tree(sk[0], sk[1:], pool, np.random.default_rng(1), namespace=7, force="matched")
    for s in out:
        for c in s.calls:
            assert len(c.hash_ids) == -(-c.in_tokens // 64)
            assert len(set(c.hash_ids.tolist())) == len(c.hash_ids)
            assert (np.asarray(c.hash_ids) >> 32 == 7).all()
    assert out[0].provenance["stretch"] == pytest.approx(len(sk[0].calls) / 9)
    # stretched grow calls still chain: every added call reuses the whole previous prompt
    if scale == 1.0 and n_extra:
        h = hits(frame_of(out[:1]))
        nb = [len(c.hash_ids) for c in out[0].calls]
        assert (h[-30:] == nb[-31:-1]).all()            # (the first added prompts are under 8K tokens: side calls)


def test_truncated_skeleton_and_side_calls(pool, real):
    sk = skeleton(real, "A")
    sk.calls = sk.calls[:5]
    out = F.fill(sk, pool, np.random.default_rng(0), force="matched")
    h = hits(frame_of([out]))
    assert h.tolist() == [0, 0, 300, 0, 320]           # the call after the side call resumes the main chain
    sim = F.fill(sk, pool, np.random.default_rng(0), force="simulated")
    assert hits(frame_of([sim])).tolist() == [0, 5, 300, 0, 4]      # the growing chain loses it


def test_children_share_with_sibling_not_by_accident(pool, real):
    sk = [skeleton(real, s) for s in ("A", "A/c1", "A/c2")]
    out = F.fill_tree(sk[0], sk[1:], pool, np.random.default_rng(0), k=1)
    c1, c2 = out[1].calls, out[2].calls
    assert (c2[0].hash_ids[:180] == c1[1].hash_ids[:180]).all() and c2[0].hash_ids[180] != c1[1].hash_ids[180]
    assert not set(out[0].calls[-1].hash_ids.tolist()) & set(c1[0].hash_ids.tolist())
    # a pool child that had no sibling yet gives its pattern to a later-born child: pool-wide share
    late = skeleton(real, "A/c1", new_id="X/late", parent="X")
    late.start_offset_s = 60.0
    first = skeleton(real, "A/c1", new_id="X/first", parent="X")
    root = skeleton(real, "A", new_id="X")
    o = F.fill_tree(root, [first, late], pool, np.random.default_rng(0), partners={"X/first": "A/c1", "X/late": "A/c1"},
                    force="matched")
    n = len(o[2].calls[0].hash_ids)
    shared = int(round(pool.sib_share * n))
    assert (o[2].calls[0].hash_ids[:shared] == o[1].calls[-1].hash_ids[:shared]).all()
    assert o[2].calls[0].hash_ids[shared] != o[1].calls[-1].hash_ids[shared]


def test_namespaces_and_shared_prefix(pool, real):
    a = skeleton(real, "A", new_id="g1")
    b = skeleton(real, "A", new_id="g2")
    kid = skeleton(real, "A/c1", new_id="g2/k", parent="g2")
    out = F.fill_sessions([a, kid, b], pool, np.random.default_rng(0), force="matched")
    assert [s.id for s in out] == ["g1", "g2/k", "g2"]
    ids = [set(np.concatenate([c.hash_ids for c in s.calls]).tolist()) for s in out]
    assert not ids[0] & ids[2] and not ids[0] & ids[1]
    assert out[0].provenance["namespace"] != out[2].provenance["namespace"]
    assert out[1].provenance["namespace"] == out[2].provenance["namespace"]
    out = F.fill_sessions([a, kid, b], pool, np.random.default_rng(0), force="matched", shared_prefix_tokens=64 * 50,
                          shared_child_prefix_tokens=64 * 20)
    m1, m2 = out[0].calls[1].hash_ids, out[2].calls[1].hash_ids       # first main calls of the two roots
    assert (m1[:50] == m2[:50]).all() and (m1[:50] == np.arange(50)).all() and m1[50] != m2[50]
    assert (out[0].calls[-1].hash_ids[:50] == np.arange(50)).all()     # still there after the drop (fresh chain)
    assert out[0].calls[0].hash_ids[0] >= 1 << 32                      # side calls do not carry it
    assert (out[1].calls[0].hash_ids[:20] == np.arange(20) + F.CHILD_PREFIX_BASE).all()
    assert all(len(c.hash_ids) == -(-c.in_tokens // 64) for s in out for c in s.calls)


# --------------------------------------------------------------------------------- fallback
def test_fallback_and_provenance(pool, real):
    sk = skeleton(real, "A", new_id="z")
    far = F.fill(sk, pool, np.random.default_rng(0), max_distance=-1.0)
    assert far.provenance["fill"] == "simulated" and far.provenance["fill_reason"] == "distance"
    assert far.provenance["pool_id"] == "A" and far.provenance["distance"] == pytest.approx(0.0, abs=1e-9)
    long = skeleton(real_frame("L", n_extra=200), "L")
    st = F.fill(long, pool, np.random.default_rng(0), max_distance=1e9, max_stretch=8.0)
    assert st.provenance["fill"] == "simulated" and st.provenance["fill_reason"] == "stretch"
    assert st.provenance["stretch"] == pytest.approx(209 / 9)
    ok = F.fill(long, pool, np.random.default_rng(0), max_distance=1e9, max_stretch=30.0)
    assert ok.provenance["fill"] == "matched" and ok.provenance["fill_reason"] == "ok"
    none = F.fill(sk, None, np.random.default_rng(0))
    assert none.provenance["fill"] == "simulated" and none.provenance["fill_reason"] == "empty_pool"
    # the simulated path is the frozen chain: same hits as attach_hash_ids on the same sizes
    df = pd.DataFrame({"session_id": "z", "req_idx": range(len(sk.calls)), "t_rel": F.session_clock(sk),
                       "in_tokens": [c.in_tokens for c in sk.calls], "new_tokens": [c.new_tokens for c in sk.calls]})
    ref = attach_hash_ids(df)
    assert (hits(ref) == hits(frame_of([far]))).all()
    assert all(len(c.hash_ids) == -(-c.in_tokens // 64) for c in far.calls)
    t = F.provenance_table([far, st, ok])
    assert t["fill"].tolist() == ["simulated", "simulated", "matched"]


def test_empty_session_and_position_alignment(pool, real):
    e = Session(id="e", parent_id=None, start_offset_s=0.0, features={}, calls=[])
    assert F.fill(e, pool, np.random.default_rng(0)).calls == []
    sk = skeleton(real, "A")
    out = F.fill(sk, pool, np.random.default_rng(0), k=1, align="position")
    assert (hits(frame_of([out])) == [s for _, _, s in ROOT]).all()   # identical sizes: also exact


def test_resume_refers_to_the_high_water_call():
    spec = [(300, -1, 0), (320, 0, 300), (200, -1, 0), (210, -1, 0), (340, 1, 320), (350, 4, 340)]
    rows = [dict(session_id="R", parent_session_id=None, req_idx=i, t_rel=10.0 * i, t_root_rel=10.0 * i,
                 in_tokens=64 * len(x), out_tokens=10, latency_s=2.0, hash_ids=np.array(x), block_size=64)
            for i, x in enumerate(_ids(spec, 0))]
    df = pd.DataFrame(rows)
    pool = F.build_pool(df)
    e = pool.entry("R")
    assert e.rclass.tolist() == [-1, 1, -1, -1, 2, 1] and e.typ[4] == F.RESUME
    # a skeleton with TWO one-off prompts before the chain resumes still finds the chain
    sizes = [300, 320, 200, 210, 150, 340, 350]
    sk = Session(id="s", parent_id=None, start_offset_s=0.0, features={}, calls=[
        Call(idx=i, kind="unknown", gap_before_s=1.0, latency_s=1.0, in_tokens=64 * n, new_tokens=64, out_tokens=1,
             hash_ids=None, tool_category=None) for i, n in enumerate(sizes)])
    out = F.fill(sk, pool, np.random.default_rng(0), force="matched")
    assert hits(frame_of([out])).tolist() == [0, 300, 0, 0, 0, 320, 340]
