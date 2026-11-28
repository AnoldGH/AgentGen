"""Tests for the Section 3 pipeline on synthetic schema-conforming data.

    python -m pytest experiments/s3/test_s3.py -q
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from agentgen.gen import AgentGen, NaiveGenerator
from agentgen.gen.archetypes import ArchetypeModel
from agentgen.gen.common import SCHEMA_COLUMNS, attach_hash_ids
from agentgen.gen.writers import write_mooncake
from experiments.s3 import ladder, scoring
from experiments.s3.synth_data import make


@pytest.fixture(scope="module")
def data():
    return make(n_users=30, days=7, sessions_total=300, seed=1)


@pytest.fixture(scope="module")
def span(data):
    t0 = float(data["t_abs"].min())
    return t0, float(data["t_abs"].max() - t0) + 1


def _block_sim(df, ttl_s, bs=64):
    """Naive block-level TTL simulator, session scope, refresh on access."""
    d = attach_hash_ids(scoring.prep(df), bs)
    d = d.sort_values(["session_id", "req_idx"])
    tcol = "t_abs"
    hits = []
    for _, g in d.groupby("session_id", sort=False):
        last = {}
        for _, r in g.iterrows():
            t = r[tcol]
            n = 0
            for h in r["hash_ids"]:
                if h in last and (ttl_s is None or t - last[h] <= ttl_s):
                    n += 1
                else:
                    break
            hits.append(min(n * bs, r["in_tokens"]))
            for h in r["hash_ids"]:
                last[h] = t
    return float(np.sum(hits) / d["in_tokens"].sum())


def test_chain_sim_equals_block_sim(data):
    sub = data[data["session_id"].isin(data["session_id"].unique()[:40])]
    d = scoring.prep(sub)
    for ttl in (None, 60.0, 300.0):
        assert abs(scoring.ratio(d, scoring.chain_hits(d, ttl)) - _block_sim(sub, ttl)) < 1e-9


@pytest.mark.parametrize("level", ["G1", "G2", "G3", "G4", "G5"])
def test_generators_schema_and_spec(data, span, level):
    t0, dur = span
    tr, te = ladder.split_users(data)
    n = te["session_id"].nunique()
    if level == "G1":
        g = NaiveGenerator().fit(tr).generate(n, dur, seed=0, t0=t0)
    else:
        g = AgentGen.level(level).fit(tr, t0, dur).generate(n, dur, te["client_id"].nunique(), seed=0, t0=t0)
    assert list(g.columns)[:len(SCHEMA_COLUMNS)] == SCHEMA_COLUMNS
    assert g["session_id"].nunique() == n
    assert (g["new_tokens"] <= g["in_tokens"]).all() and (g["new_tokens"] >= 0).all()
    assert (g.groupby("session_id")["req_idx"].min() == 0).all()
    # closed loop: requests of a session are strictly ordered in time
    s = g.sort_values(["session_id", "req_idx"])
    assert (s.groupby("session_id")["t_abs"].diff().dropna() >= 0).all()
    S = scoring.summarize(g, t0, dur)
    assert 0 <= S["hit_ttl1"] <= S["hit_ttl60"] <= S["hit_inf"] <= 1


def test_clients_create_user_skew(data, span):
    t0, dur = span
    tr, te = ladder.split_users(data)
    n = te["session_id"].nunique()
    m = ArchetypeModel.fit(tr)
    g3 = AgentGen.level("G3").fit(tr, t0, dur, model=m).generate(n, dur, te["client_id"].nunique(), seed=0, t0=t0)
    g4 = AgentGen.level("G4").fit(tr, t0, dur, model=m).generate(n, dur, te["client_id"].nunique(), seed=0, t0=t0)
    assert g3["client_id"].nunique() == n  # one client per session before G4
    assert g4["client_id"].nunique() <= te["client_id"].nunique()


def test_compaction_and_gap_split(data, span):
    t0, dur = span
    m = ArchetypeModel.fit(data)
    g = AgentGen.level("G5").fit(data, t0, dur, model=m).generate(300, dur, 30, seed=0, t0=t0)
    assert (g["kind"] == "compaction").any()
    S = scoring.summarize(g, t0, dur)
    assert S["gap_cross_p50"] > 10 * S["gap_intra_p50"]


def test_archetypes_yaml_and_mapping(data, tmp_path):
    m = ArchetypeModel.fit(data)
    p = tmp_path / "a.yaml"
    m.to_yaml(p)
    import yaml
    y = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert y["clustering"]["k"] == len(y["archetypes"]) >= 2
    for a in y["archetypes"].values():
        assert a["copilot_abs"] in {"Readers", "Coders", "Terminal", "Deep-loop", "Chat-only"}
        for dd in a["skeleton"]["dists"].values():
            assert "family" in dd and "params" in dd


def test_mooncake_prefix_chains(data, span, tmp_path):
    t0, dur = span
    g = AgentGen.level("G5").fit(data, t0, dur).generate(20, dur, 5, seed=0, t0=t0)
    p = tmp_path / "t.jsonl"
    write_mooncake(g, p)
    recs = [json.loads(x) for x in p.read_text().splitlines()]
    assert recs and all(set(r) == {"timestamp", "input_length", "output_length", "hash_ids", "session_id"}
                        for r in recs)
    assert all(a["timestamp"] <= b["timestamp"] for a, b in zip(recs, recs[1:]))
    by = {}
    for r in recs:
        by.setdefault(r["session_id"], []).append(r)
    owners = {}
    for sid, rs in by.items():
        for r in rs:
            assert len(r["hash_ids"]) == max(1, -(-r["input_length"] // 64))
            for h in r["hash_ids"]:
                assert owners.setdefault(h, sid) == sid  # no cross-session sharing
        for a, b in zip(rs, rs[1:]):  # non-compaction steps extend the previous chain
            k = 0
            while k < min(len(a["hash_ids"]), len(b["hash_ids"])) and a["hash_ids"][k] == b["hash_ids"][k]:
                k += 1
            assert set(b["hash_ids"][k:]).isdisjoint(a["hash_ids"])


def test_ladder_end_to_end(data):
    res, summ, model, _ = ladder.run_split(data, 0, (0,), ["G1", "G2", "G5"], log=lambda *_: None)
    assert set(res["gen"]) >= {"R-train", "G1", "G2", "G5"}
    assert res.drop(columns=["split", "seed", "gen"]).notna().all().all()
