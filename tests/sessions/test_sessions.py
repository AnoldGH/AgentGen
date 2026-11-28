import numpy as np
import pandas as pd
import pytest

import agentgen  # noqa: F401
from agentgen import cachesim
from agentgen.schema import COLUMNS, validate
from agentgen.sessions import Call, Session, from_unified, phi, to_unified
from experiments.s3.synth_data import make


def frame(rows):
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df["source"] = "toy"
    return df


def session(sid, ins, kinds, gaps, lats, tools=None, outs=None, parent=None, root_off=0.0, turn=True):
    rows, t, turn_idx = [], 0.0, -1
    for i, n in enumerate(ins):
        if i:
            t += lats[i - 1] + gaps[i]
        if kinds[i] == "user":
            turn_idx += 1
        rows.append(dict(session_id=sid, parent_session_id=parent, req_idx=i,
                         turn_idx=(max(turn_idx, 0) if turn else None), kind=kinds[i], t_rel=t,
                         t_root_rel=root_off + t, in_tokens=n, new_tokens=None if i else n,
                         out_tokens=(outs[i] if outs else 10), gap_before_s=None if i == 0 else gaps[i],
                         latency_s=lats[i], tool_names=(tools[i] if tools else None)))
    for i in range(1, len(rows)):
        rows[i]["new_tokens"] = max(ins[i] - ins[i - 1], 0) if ins[i] >= ins[i - 1] else ins[i]
    return rows


@pytest.fixture(scope="module")
def toy():
    a = session("a", [30000, 31000, 33000, 9000, 9500], ["user", "tool_result", "tool_result", "user", "tool_result"],
                [0, 2.0, 4.0, 100.0, 6.0], [1.0, 1.0, 1.0, 1.0, 2.0],
                tools=[["Read", "Bash", "Bash"], ["Edit"], [], ["Bash"], None])
    b = session("b", [640, 1280], ["user", "user"], [0, 400.0], [1.0, 1.0], tools=[None, None])
    return frame(a + b)


@pytest.fixture(scope="module")
def syn():
    return make(n_users=20, days=5, seed=1, sessions_total=250)


# ----------------------------------------------------------------------------- types
def test_round_trip(toy):
    ss = from_unified(toy)
    assert [s.id for s in ss] == ["a", "b"] and all(isinstance(c, Call) for s in ss for c in s.calls)
    u = to_unified(ss)
    validate(u)
    assert u["t_abs"].isna().all() and u["t_rel"].notna().all()
    ref = toy.sort_values(["session_id", "req_idx"]).reset_index(drop=True)
    for c in ("session_id", "req_idx", "kind", "in_tokens", "out_tokens", "new_tokens", "turn_idx", "source"):
        assert u[c].astype(object).tolist() == ref[c].astype(object).tolist(), c
    for c in ("t_rel", "gap_before_s", "latency_s"):
        np.testing.assert_allclose(u[c].astype(float), ref[c].astype(float), err_msg=c)
    assert u["tool_names"].tolist()[:5] == [["exec"], ["edit"], None, ["exec"], None]
    # a second trip is the identity, and features survive the trip
    u2 = to_unified(from_unified(u))
    pd.testing.assert_frame_equal(u, u2)
    f1, f2 = phi.session_features(toy), phi.session_features(u)
    pd.testing.assert_frame_equal(f1, f2)
    assert ss[0].features["calls"] == 5 and set(ss[0].features) == set(phi.FEATURES)


def test_round_trip_synthetic_and_hashes(syn):
    d = cachesim.synthesize_hash_ids(syn[syn["session_id"].isin(syn["session_id"].unique()[:20])])
    d["latency_s"] = 1.5
    d["t_rel"] = d.groupby("session_id")["gap_before_s"].cumsum() + 1.5 * d["req_idx"]
    ss = from_unified(d, features=False)
    u = to_unified(ss)
    validate(u)
    ref = d.sort_values(["session_id", "req_idx"]).reset_index(drop=True)
    assert all(list(a) == list(b) for a, b in zip(u["hash_ids"], ref["hash_ids"]))
    assert (u["block_size"] == 64).all() and u["client_id"].tolist() == ref["client_id"].tolist()
    np.testing.assert_allclose(u["t_rel"].astype(float), ref["t_rel"].astype(float), atol=1e-6)
    # generator kind "compaction" becomes a flag; the trigger kind is restored from the turn structure
    flags = [c.compaction for s in ss for c in s.calls]
    assert np.array_equal(np.array(flags)[(ref["kind"] == "compaction").to_numpy()],
                          np.ones((ref["kind"] == "compaction").sum(), bool))
    assert set(u["kind"]) <= {"user", "tool_result"}


def test_children_and_spawns():
    root = session("r", [640, 1280, 1920], ["unknown"] * 3, [0, 10.0, 10.0], [1.0, 1.0, 1.0], turn=False)
    c1 = session("r/c1", [640, 700], ["subagent", "unknown"], [0, 1.0], [1.0, 5.0], parent="r", root_off=12.0, turn=False)
    c2 = session("r/c2", [640], ["subagent"], [0], [30.0], parent="r", root_off=15.0, turn=False)
    c3 = session("r/c3", [640], ["subagent"], [0], [1.0], parent="r", root_off=100.0, turn=False)
    df = frame(root + c1 + c2 + c3)
    ss = {s.id: s for s in from_unified(df)}
    assert ss["r"].calls[1].spawns == ["r/c1", "r/c2"] and ss["r"].calls[2].spawns == ["r/c3"]
    assert ss["r/c2"].parent_id == "r" and ss["r/c2"].start_offset_s == 15.0
    f = phi.session_features(df).set_index("session_id")
    assert f.loc["r", "children"] == 3 and f.loc["r", "max_live_children"] == 2 and f.loc["r/c1", "children"] == 0
    assert np.isnan(f.loc["r", "turns"]) and np.isnan(f.loc["r", "tool_wait_med_s"])  # no turn information
    u = to_unified(list(ss.values()))
    validate(u)
    assert u.loc[u["session_id"] == "r/c2", "t_root_rel"].iloc[0] == 15.0
    pd.testing.assert_frame_equal(phi.session_features(u), phi.session_features(df))
    S = phi.summarize(df)
    assert S["scalars"]["spawn_share"] == 1.0


# -------------------------------------------------------------------------- features
def test_feature_values(toy):
    f = phi.session_features(toy, extra=True).set_index("session_id")
    assert list(f.columns[:len(phi.FEATURES)]) == phi.FEATURES
    a = f.loc["a"]
    assert (a["turns"], a["calls"], a["first_prompt"], a["compactions"]) == (2, 5, 30000, 1)
    assert a["duration_s"] == pytest.approx(2 + 4 + 100 + 6 + 4 * 1.0 + 2.0)
    assert a["new_tokens_med"] == pytest.approx(np.median([1000, 2000, 9000, 500]))
    assert a["tool_wait_med_s"] == pytest.approx(4.0) and a["human_pause_med_s"] == pytest.approx(100.0)
    assert a["tool_share_exec"] == pytest.approx(2 / 3) and a["tool_share_edit"] == pytest.approx(1 / 3)
    assert a["calls_per_turn"] == 2.5 and np.isnan(a["children"]) and np.isnan(a["provider"])
    # unbounded reuse: whole blocks of the previous prompt when the prompt grew, nothing after the rewrite
    reuse = (30000 // 64) * 64 + (31000 // 64) * 64 + 0 + (9000 // 64) * 64
    assert a["cacheable_share"] == pytest.approx(reuse / (30000 + 31000 + 33000 + 9000 + 9500))
    b = f.loc["b"]
    assert np.isnan(b["tool_share_exec"]) and np.isnan(b["tool_wait_med_s"]) and b["human_pause_med_s"] == 400.0
    assert b["kv_ttl5"] == pytest.approx(10 * (1 + 300) + 20 * (1 + 300)) and b["kv_session"] == pytest.approx(10 * 401 + 20)


def test_provider_and_tool_category():
    assert [phi.tool_category(c) for c in phi.TOOL_CATEGORIES] == phi.TOOL_CATEGORIES
    assert phi.call_tool_category(pd.Series([["Read", "Bash", "Bash"], [], None, ["Edit", "Read"]])).tolist() == \
        ["exec", None, None, "edit"]
    rows = session("claude:1", [640], ["user"], [0], [1.0]) + session("codex:2", [640], ["user"], [0], [1.0]) \
        + session("x", [640], ["user"], [0], [1.0])
    df = frame(rows)
    df["model"] = [None, None, "gpt-5.5"]
    f = phi.session_features(df).set_index("session_id")["provider"]
    assert f["claude:1"] == 0 and f["codex:2"] == 1 and f["x"] == 1
    s = from_unified(df)
    assert phi.session_features(to_unified(s)).set_index("session_id")["provider"].tolist() == f.sort_index().tolist()


# --------------------------------------------------------------------------- Level 2
def test_closed_form_equals_cachesim(syn):
    d = syn.copy()
    rng = np.random.default_rng(0)
    d["latency_s"] = rng.exponential(3.0, len(d))
    d = to_unified(from_unified(d, features=False))  # consistent closed-loop t_rel
    p = phi.prep(d)
    A, B = phi.cache_hits(p, "closed", lru=False), phi.cache_hits(p, "cachesim", lru=False)
    assert set(A) == {"unbounded", "ttl1", "ttl5", "ttl10", "ttl60"}
    for k in A:
        np.testing.assert_allclose(A[k], B[k], err_msg=k)
    assert 0 < A["ttl1"].sum() < A["ttl5"].sum() <= A["unbounded"].sum()
    # with real hash ids the cachesim engine is picked and reads them
    h = cachesim.synthesize_hash_ids(d)
    assert phi.joint_engine(d, h) == "cachesim" and phi.joint_engine(d, d) == "closed"
    np.testing.assert_allclose(phi.cache_hits(phi.prep(h), "auto", lru=False)["ttl5"], A["ttl5"])
    # LRU: session-granular closed form tracks the block simulator on the canonical schedule
    a = phi.lru_hit_ratio(p, "closed")
    b = phi.lru_hit_ratio(p, "cachesim")
    assert abs(a - b) < 0.02


def test_lru_by_hand():
    s1 = session("s1", [6400, 6400], ["user", "user"], [0, 100.0], [0.0, 0.0])
    s2 = session("s2", [6400, 6400], ["user", "user"], [0, 100.0], [0.0, 0.0])
    p = phi.prep(frame(s1 + s2))
    t = np.array([0.0, 100.0, 50.0, 150.0])  # interleaved: s1, s2, s1, s2
    assert phi._lru_session_hits(p, t, 12800).tolist() == [0, 6400, 0, 6400]  # both fit
    assert phi._lru_session_hits(p, t, 6400).tolist() == [0, 0, 0, 0]         # each evicts the other
    assert phi._lru_session_hits(p, np.array([0.0, 1.0, 50.0, 51.0]), 6400).tolist() == [0, 6400, 0, 6400]


# --------------------------------------------------------------------------- metrics
def test_compare_identity_and_anchors(syn):
    users = sorted(syn["client_id"].unique())
    train, test = syn[syn["client_id"].isin(users[:14])], syn[syn["client_id"].isin(users[14:])]
    e = phi.compare(test, test)
    assert set(e) == {m for m, lv in phi.METRICS.items() if lv != "novelty"}
    assert all(v == 0 or np.isnan(v) for v in e.values())
    assert np.isnan(e["fanout_spawn_share"]) and e["joint_energy"] == 0
    n = test["session_id"].nunique()
    rep, bad = phi.anchor_replay(train, n, 0), phi.anchor_bad(train, n, 0)
    validate(bad.drop(columns=["model"], errors="ignore"))
    assert rep["session_id"].nunique() == n and bad["session_id"].nunique() == n
    er, eb = phi.compare(test, rep, train_df=train), phi.compare(test, bad, train_df=train)
    assert set(er) == set(phi.METRICS)
    for m in ("lag1_prompt", "hit_unbounded", "hit_ttl5", "c_new_tokens", "joint_energy", "f_cacheable_share"):
        assert eb[m] > 3 * er[m] + 0.02, m
    assert er["novelty_dup_share"] == 1.0 and er["novelty_median_ratio"] == 0.0 and er["novelty_ks"] > 0.9
    assert eb["novelty_dup_share"] == 0.0 and eb["novelty_median_ratio"] > 1.5
    # the same sessions through the object path give the same errors (hit ratios to rounding only: a
    # Session drops cached_tokens_reported, and in - new_tokens can differ from it by a token)
    e2 = phi.compare(test, from_unified(rep, features=False))
    for m in ("f_calls", "c_prompt", "f_tool_share_exec", "compaction_share"):
        assert e2[m] == pytest.approx(er[m], abs=1e-9), m
    assert e2["hit_ttl5"] == pytest.approx(er["hit_ttl5"], abs=1e-4)
    held = phi.session_features(test)
    nov = phi.novelty(phi.session_features(train), held, held)
    assert nov["novelty_median_ratio"] == pytest.approx(1.0) and nov["novelty_ks"] == 0.0


def test_distances():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 3))
    assert phi.energy_distance(X, X) == 0.0
    null = phi.energy_distance(X, rng.normal(size=(800, 3)))
    assert null < 0.1
    assert phi.energy_distance(X, rng.normal(size=(800, 3)) + [1, 0, 0]) > 0.5
    # same marginals, different dependence: marginal W1 is blind, the joint metric is not
    Y = X.copy()
    Y[:, 1] = Y[:, 0]
    Z = np.column_stack([rng.permutation(Y[:, 0]), Y[:, 1], Y[:, 2]])
    assert phi.energy_distance(Y, Z) > max(0.2, 2 * null)
    assert phi.w1([0, 9, 99], [0, 9, 99]) == 0 and phi.w1([9, 9], [99, 99]) == pytest.approx(1.0)
    assert np.isnan(phi.w1([np.nan], [1.0])) and phi.top_share([1] * 19 + [81]) == pytest.approx(0.81)
    assert phi.nn_distance(np.array([[0.0, 0], [3, 4]]), np.array([[0.0, 0]])).tolist() == [0.0, 5.0]


# --------------------------------------------------------------------- decision rule
def _long(vals):
    rows = []
    for variant, per_metric in vals.items():
        for metric, per_split in per_metric.items():
            for sp, v in enumerate(per_split):
                for seed in (0, 1):
                    rows.append(dict(variant=variant, split=sp, seed=seed, metric=metric, value=v))
    return pd.DataFrame(rows)


def test_decision_rule():
    long = _long({
        "floor": {"c_prompt": [0.05, 0.06, 0.07], "hit_ttl5": [0.01, 0.02, 0.03], "top5_share": [0.02, 0.03, 0.04],
                  "f_children": [np.nan] * 3},
        "replay": {"c_prompt": [0.06] * 3, "hit_ttl5": [0.02] * 3, "top5_share": [0.03] * 3, "f_children": [np.nan] * 3},
        "bad": {"c_prompt": [0.06] * 3, "hit_ttl5": [0.6] * 3, "top5_share": [0.3] * 3, "f_children": [np.nan] * 3},
        "v1": {"c_prompt": [0.13] * 3, "hit_ttl5": [0.025] * 3, "top5_share": [0.2] * 3, "f_children": [np.nan] * 3,
               "novelty_median_ratio": [0.1] * 3},
        "v2": {"c_prompt": [0.065] * 3, "hit_ttl5": [0.1] * 3, "top5_share": [0.2] * 3, "f_children": [np.nan] * 3,
               "novelty_median_ratio": [1.1] * 3},
    })
    t = phi.summary_table(long, "v1")
    assert t.loc["c_prompt", "sd"] == pytest.approx(0.01)
    assert t["verdict"].to_dict() == {"f_children": "n/a", "c_prompt": "bad*", "top5_share": "neutral",
                                      "hit_ttl5": "good", "novelty_median_ratio": "memorizing"}
    assert phi.summary_table(long, "bad").loc["hit_ttl5", "verdict"] == "bad"
    assert phi.summary_table(long, "v2").loc["novelty_median_ratio", "verdict"] == "ok"
    tab, verdict = phi.improvement(long, "v1", "v2", target="c_prompt")
    assert tab.loc["c_prompt", "change"] == "improved" and tab.loc["hit_ttl5", "change"] == "worsened"
    assert tab.loc["top5_share", "change"] == "same" and "does NOT improve" in verdict
    _, verdict = phi.improvement(long[long["metric"] != "hit_ttl5"], "v1", "v2", target="c_prompt")
    assert verdict.startswith("v2 IMPROVES on c_prompt")
    _, verdict = phi.improvement(long, "v2", "v1")
    assert "does NOT improve" in verdict


# -------------------------------------------------------------------------- harness
def test_harness(syn, tmp_path, monkeypatch):
    from experiments.s3.ladder import split_users
    from experiments.sessions import evaluate as ev
    from experiments.sessions.registry import VARIANTS, load_all, register
    tr, te = ev.split_developers(syn, 1)
    tr2, te2 = split_users(syn, seed=1)
    assert tr.index.equals(tr2.index) and te.index.equals(te2.index)
    assert not set(tr["client_id"]) & set(te["client_id"])
    load_all()
    assert {"replay", "bad", "g5_old"} <= set(VARIANTS)
    if "_test_sessions" not in VARIANTS:
        register("_test_sessions")(lambda train, n, seed: from_unified(phi.anchor_replay(train, n, seed), features=False))
    monkeypatch.setattr(ev, "OUT", tmp_path)
    monkeypatch.setattr(ev, "load", lambda source="tracelab": syn)
    monkeypatch.setattr(ev, "_key", lambda *a: "k")
    m, table = ev.evaluate("_test_sessions", splits=(0, 1), seeds=(0,), log=lambda *a: None)
    VARIANTS.pop("_test_sessions")
    assert (tmp_path / "_test_sessions" / "metrics.csv").exists() and (tmp_path / "_anchors" / "metrics.csv").exists()
    assert len(m) == 2 * len(phi.METRICS) and {"value", "floor", "replay", "bad"} <= set(m.columns)
    assert table.loc["hit_unbounded", "verdict"].startswith("good") and table.loc["novelty_median_ratio", "verdict"] == "memorizing"
    np.testing.assert_allclose(table.loc["c_prompt", "_test_sessions"], table.loc["c_prompt", "replay"])
    b, tb = ev.evaluate("bad", splits=(0, 1), seeds=(0,), log=lambda *a: None)
    assert tb.loc["hit_unbounded", "verdict"] == "bad" and tb.loc["lag1_prompt", "verdict"] == "bad"
    t, verdict = ev.compare("bad", "_test_sessions", target="hit_unbounded", log=lambda *a: None)
    assert t.loc["hit_unbounded", "change"] == "improved"
