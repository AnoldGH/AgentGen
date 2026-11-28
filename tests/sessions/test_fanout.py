"""Tests for agentgen.sessions.fanout on small synthetic data (no trace files needed)."""
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import pandas as pd
import pytest

from agentgen.sessions import fanout as F


def _rows(sid, parent, starts, lat, in_tok=1000, out_tok=50, model="m-big"):
    return [dict(session_id=sid, parent_session_id=parent, req_idx=i, t_root_rel=float(t),
                 latency_s=float(lat), in_tokens=in_tok, out_tokens=out_tok, model=model)
            for i, t in enumerate(starts)]


def hand_frame() -> pd.DataFrame:
    """Root r1: 5 calls at 0, 10, 20, 100, 110 (latency 2). Call 1 spawns a batch of two children
    (starts 12.5 and 13.0) which the parent waits for; call 3 spawns one child DURING its
    response (start 101) that outlives the next parent call. Root r2 never spawns."""
    rows = _rows("r1", None, [0, 10, 20, 100, 110], 2)
    rows += _rows("r1/a", "r1", [12.5, 14, 16], 1, model="m-haiku")      # ends 17
    rows += _rows("r1/b", "r1", [13.0, 15], 1)                             # ends 16
    rows += _rows("r1/c", "r1", [101, 105, 115], 2)                        # ends 117
    rows += _rows("r2", None, [0, 5, 9], 1)
    return pd.DataFrame(rows)


def synth_frame(n_roots=150, seed=0) -> pd.DataFrame:
    """Roots with 10 or 60 calls; long roots spawn with prob 0.8, short ones with prob 0.1."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_roots):
        n = 60 if r % 2 else 10
        t = np.arange(n) * 10.0
        rid = f"root{r}"
        rows += _rows(rid, None, t, 2)
        if rng.random() < (0.8 if n == 60 else 0.1):
            for e, k in enumerate(rng.choice(n - 1, size=rng.integers(1, 4), replace=False)):
                for j in range(int(rng.integers(1, 4))):
                    c = int(rng.geometric(0.2))
                    st = t[k] + 2 + 0.5 + j * 0.3
                    rows += _rows(f"{rid}/e{e}c{j}", rid, st + np.arange(c) * 1.5, 1,
                                  in_tok=int(rng.lognormal(8, 0.5)), model="m-haiku" if j else "m-big")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- extraction
def test_spawning_call_prefers_call_in_flight():
    cs, ce = np.array([0.0, 10.0, 20.0]), np.array([2.0, 12.0, 22.0])
    assert F.spawning_call([11.0], cs, ce)[0] == 1          # inside call 1
    assert F.spawning_call([15.0], cs, ce)[0] == 1          # after call 1 ended, before call 2
    assert F.spawning_call([2.0], cs, ce)[0] == 0           # exactly at the end of call 0
    assert F.spawning_call([-1.0], cs, ce)[0] == 0          # before anything: call 0


def test_extract_hand_built_session():
    t = F.extract(hand_frame())
    R, C, E = t.roots, t.children, t.events
    assert list(R.index) == ["r1", "r2"]
    assert R.at["r1", "calls"] == 5 and R.at["r1", "children"] == 3 and R.at["r1", "events"] == 2
    assert R.at["r2", "children"] == 0 and R.at["r2", "max_live"] == 0
    assert R.at["r1", "max_live"] == 2
    assert R.at["r1", "calls_while_child"] == 1             # the call at t=110 (child c alive)
    assert C.at["r1/a", "spawn_idx"] == 1 and C.at["r1/b", "spawn_idx"] == 1
    assert C.at["r1/a", "rank"] == 0 and C.at["r1/b", "rank"] == 1
    assert C.at["r1/a", "offset_s"] == pytest.approx(0.5) and not C.at["r1/a", "in_stream"]
    assert C.at["r1/b", "stagger_s"] == pytest.approx(0.5)
    assert C.at["r1/c", "spawn_idx"] == 3 and C.at["r1/c", "in_stream"]
    assert C.at["r1/c", "start_frac"] == pytest.approx(0.5)
    assert C.at["r1/c", "offset_s"] == pytest.approx(-1.0)
    assert C.at["r1/a", "calls"] == 3 and C.at["r1/a", "duration_s"] == pytest.approx(4.5)
    assert (C["depth"] == 1).all()
    ev = E.set_index("spawn_idx")
    assert ev.at[1, "size"] == 2 and bool(ev.at[1, "joined"])        # next call (t=20) after 17
    assert ev.at[3, "size"] == 1 and not bool(ev.at[3, "joined"])    # next call (t=110) before 117
    assert ev.at[3, "calls_during"] == 1
    # sibling overlap: a's calls at 14 and 16 fall inside b = [13, 16); b's calls both inside a
    assert C.at["r1/a", "sib_calls"] == 1 and C.at["r1/b", "sib_calls"] == 2 and C.at["r1/c", "sib_calls"] == 0


def test_extract_nested_depth():
    df = hand_frame()
    df = pd.concat([df, pd.DataFrame(_rows("r1/c/x", "r1/c", [106, 107], 0.5))], ignore_index=True)
    t = F.extract(df)
    assert t.children.at["r1/c/x", "depth"] == 2 and t.children.at["r1/c/x", "root"] == "r1"
    assert t.roots.at["r1", "children"] == 4
    assert F.characterize(t)["nesting"]["max_depth"] == 2


def test_max_overlap_and_alive():
    assert F.max_overlap([0, 1, 2], [5, 3, 4]) == 3
    assert F.max_overlap([0, 5], [5, 9]) == 1               # touching intervals do not overlap
    assert F.max_overlap([], []) == 0
    assert F.n_alive([0.5, 2.5, 10], [0, 1, 2], [5, 3, 4]).tolist() == [1, 3, 0]


# ---------------------------------------------------------------- distributions
def test_fit_dist_recovers_named_families():
    rng = np.random.default_rng(0)
    s = F.fit_dist(rng.geometric(0.3, 600), "count", n_boot=50)
    assert s["family"] == "geometric" and s["p"] == pytest.approx(0.3, abs=0.04) and s["n"] == 600
    s = F.fit_dist(np.exp(rng.normal(2, 0.7, 600)), "positive", n_boot=50)
    assert s["family"] == "lognormal" and s["mu"] == pytest.approx(2, abs=0.1)
    s = F.fit_dist(rng.beta(0.7, 1.2, 600), "unit", n_boot=50)
    assert s["family"] == "beta" and "candidates" in s and "gof" in s


def test_fit_dist_falls_back_to_empirical():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(1, 0.05, 400), rng.normal(500, 5, 400)])
    s = F.fit_dist(x, "positive", n_boot=20)
    assert s["family"] == "empirical_quantiles" and not s["candidates"]["lognormal"]["accepted"]
    d = F.dist_draw(s, rng, 4000)
    assert 0.4 < (d < 50).mean() < 0.6                      # both modes are reproduced
    c = np.array([1] * 300 + [2] * 5 + [40] * 300)
    s = F.fit_dist(c, "count", n_boot=20)
    assert s["family"] == "empirical_table"
    assert set(np.unique(F.dist_draw(s, rng, 500))) <= {1.0, 2.0, 40.0}


@pytest.mark.parametrize("spec", [
    {"family": "geometric", "lo": 1, "p": 0.25}, {"family": "zeta", "lo": 1, "a": 2.3},
    {"family": "dlnorm", "lo": 1, "mu": 2.0, "sigma": 0.8}, {"family": "lognormal", "mu": 1.0, "sigma": 0.5},
    {"family": "beta", "a": 0.7, "b": 1.3}])
def test_cdf_and_ppf_agree(spec):
    u = np.array([0.05, 0.3, 0.5, 0.8, 0.97])
    x = F.dist_ppf(spec, u)
    assert np.all(np.diff(x) >= 0)
    c = F.dist_cdf(spec, x)
    assert np.all(c >= u - 1e-6)                            # ppf is the generalized inverse
    if spec["family"] in ("lognormal", "beta"):
        assert np.allclose(c, u, atol=1e-6)


# ---------------------------------------------------------------- model
@pytest.fixture(scope="module")
def fitted():
    t = F.extract(synth_frame())
    return t, F.fit_fanout(t, n_buckets=2, n_boot=20)


def test_fit_recovers_spawn_probability_by_bucket(fitted):
    t, m = fitted
    P = m.params
    assert P["bucket"]["feature"] == "calls" and 10 <= P["bucket"]["edges"][0] < 60
    lo, hi = P["p_spawn"]["by_bucket"]
    assert lo["n"] == hi["n"] == 75
    assert lo["p"] < 0.25 and hi["p"] > 0.65
    assert P["meta"]["n_children"] == len(t.children) and len(P["meta"]["assumptions"]) >= 4
    for key in ("n_events", "position", "size", "timing", "join", "child", "model_rel"):
        assert key in P
    assert P["child"]["marginals"]["calls"]["n"] == len(t.children)
    assert m.bucket({"calls": 10}) == 0 and m.bucket({"calls": 60}) == 1
    assert m.bucket({"calls": float("nan")}) is None and m.bucket({}, 60) == 1


def test_sample_schema_and_determinism(fitted):
    _, m = fitted
    calls = [{"latency_s": 2.0, "in_tokens": 100}] * 60
    a = m.sample({"calls": 60}, calls, np.random.default_rng(5), force_spawn=True)
    b = m.sample({"calls": 60}, calls, np.random.default_rng(5), force_spawn=True)
    assert a == b and len(a) >= 1
    keys = {"event", "spawn_call", "rank", "batch_size", "join", "join_lag_s", "start_in_stream",
            "start_frac", "start_offset_s", "features", "model_rel", "depth", "bucket"}
    for c in a:
        assert set(c) == keys
        assert 0 <= c["spawn_call"] < 60 and c["depth"] == 1 and c["bucket"] == 1
        f = c["features"]
        assert set(f) == {"calls", "duration_s", "first_prompt", "in_tokens_med", "out_tokens_med"}
        assert isinstance(f["calls"], int) and f["calls"] >= 1 and f["duration_s"] > 0
        assert c["start_offset_s"] >= -2.0 - 1e-9           # never before the spawning call starts
    ev = pd.DataFrame(a).groupby("event")
    assert (ev["spawn_call"].nunique() == 1).all() and (ev["batch_size"].first() == ev.size()).all()
    assert pd.DataFrame(a).groupby("event")["spawn_call"].first().is_unique
    assert m.sample({"calls": 60}, calls, 0, force_spawn=False) == []


def test_sample_accepts_count_objects_and_candidates(fitted):
    _, m = fitted

    class C:                                                 # stands in for sessions.types.Call
        latency_s, in_tokens = 1.0, 10

    for parent in (40, [C()] * 40, None):
        out = m.sample({"calls": 40}, parent, np.random.default_rng(1), force_spawn=True)
        assert out and all(0 <= c["spawn_call"] < 40 for c in out)
    out = m.sample({"calls": 40}, 40, np.random.default_rng(2), force_spawn=True, candidates=[7, 9])
    assert {c["spawn_call"] for c in out} <= {7, 9}
    assert m.sample({}, 0, 0) == []


def test_sample_spawn_share_follows_bucket(fitted):
    _, m = fitted
    rng = np.random.default_rng(0)
    lo = np.mean([bool(m.sample({"calls": 10}, 10, rng)) for _ in range(400)])
    hi = np.mean([bool(m.sample({"calls": 60}, 60, rng)) for _ in range(400)])
    assert abs(lo - m.p_spawn(0)) < 0.08 and abs(hi - m.p_spawn(1)) < 0.08 and hi > lo + 0.3
    pooled = np.mean([bool(m.sample({"duration_s": 5.0}, 60, rng)) for _ in range(400)])
    assert pooled > 0                                        # bucket falls back to the call count


def test_yaml_round_trip(fitted, tmp_path):
    _, m = fitted
    p = tmp_path / "fanout_model.yaml"
    m.to_yaml(p)
    m2 = F.FanoutModel.from_yaml(p)
    a = m.sample({"calls": 60}, 60, np.random.default_rng(9), force_spawn=True)
    b = m2.sample({"calls": 60}, 60, np.random.default_rng(9), force_spawn=True)
    assert a == b
    text = p.read_text(encoding="utf-8")
    for word in ("assumptions", "gof", "candidates", "n_per_bucket", "family"):
        assert word in text


def test_max_parallel_cap_inside_a_batch(fitted):
    _, m = fitted
    import copy
    m2 = F.FanoutModel(copy.deepcopy(m.params))
    m2.params["timing"]["max_parallel"] = 2
    m2.params["size"]["dist"] = {"family": "empirical_table", "values": [12], "probs": [1.0]}
    out = m2.sample({"calls": 60}, 60, np.random.default_rng(3), force_spawn=True)
    for _, g in pd.DataFrame(out).groupby("event"):
        st = g["start_offset_s"].values
        en = st + np.array([f["duration_s"] for f in g["features"]])
        assert len(g) == 12 and F.max_overlap(st, en) <= 2


def test_place_applies_join_and_never_moves_calls_earlier():
    cs, ce = np.array([0.0, 10.0, 20.0]), np.array([2.0, 12.0, 22.0])
    spec = {"spawn_call": 0, "rank": 0, "join": True, "join_lag_s": 1.0, "start_offset_s": 0.5,
            "features": {"calls": 3, "duration_s": 30.0}}
    pl = F.place(cs, ce, [spec])
    assert pl["child_start"][0] == pytest.approx(2.5) and pl["child_end"][0] == pytest.approx(32.5)
    assert pl["call_start"].tolist() == pytest.approx([0.0, 33.5, 43.5])   # shifted by 23.5
    assert cs.tolist() == [0.0, 10.0, 20.0]                                # inputs untouched
    free = F.place(cs, ce, [dict(spec, join=False)])
    assert free["call_start"].tolist() == [0.0, 10.0, 20.0]
    early = F.place(cs, ce, [dict(spec, start_offset_s=-99.0, join=False)])
    assert early["child_start"][0] == 0.0                                  # clipped at call start


def test_compare_is_zero_on_identical_and_summary_runs(fitted):
    t, m = fitted
    real = F.summary_real(t)
    d = F.compare(real, real)
    assert set(d) == set(F.METRICS) and all(v == pytest.approx(0, abs=1e-12) for v in d.values())
    sim = F.summary_sampled(t.roots, m.sample, 0)
    assert len(sim["children"]) == len(t.roots)
    d = F.compare(real, sim)
    assert all(np.isfinite(v) for v in d.values()) and d["spawn_share_abs"] < 0.15
    assert F.w1([0, 1, 2], [1, 2, 3]) == pytest.approx(1.0, abs=1e-6)


def test_fit_rejects_bad_arguments(fitted):
    t, _ = fitted
    with pytest.raises(ValueError):
        F.fit_fanout(t, bucket_feature="tool_share")
    with pytest.raises(ValueError):
        F.fit_fanout(t.subset(t.roots.index[t.roots.children == 0]))
    with pytest.raises(ValueError):
        F.extract(pd.DataFrame({"session_id": ["a"]}))
