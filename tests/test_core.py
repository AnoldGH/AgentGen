import numpy as np
import pandas as pd
import pytest

from agentgen import cachesim as cs
from agentgen.schema import COLUMNS, validate, write_parquet, read_parquet


def frame(rows):
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df["source"] = "toy"
    return df


def chain_session(sid, t, ins, gaps=None, lat=None, kinds=None, hashes=None, bs=4):
    rows = []
    for i, (tt, n) in enumerate(zip(t, ins)):
        rows.append(dict(session_id=sid, req_idx=i, turn_idx=0, kind=(kinds or ["unknown"] * len(t))[i],
                         t_abs=tt, t_rel=tt - t[0], in_tokens=n, out_tokens=1,
                         hash_ids=None if hashes is None else np.array(hashes[i]), block_size=bs,
                         gap_before_s=None if i == 0 else (gaps[i] if gaps else None),
                         latency_s=(lat[i] if lat else None)))
    return rows


def test_validate_ok_and_errors(tmp_path):
    df = frame(chain_session("a", [0, 1], [8, 12], hashes=[[1, 2], [1, 2, 3]]))
    validate(df)
    write_parquet(df, tmp_path / "x.parquet")
    back = read_parquet(tmp_path / "x.parquet")
    assert list(back.hash_ids[1]) == [1, 2, 3]
    bad = df.copy(); bad.loc[0, "kind"] = "weird"
    with pytest.raises(ValueError):
        validate(bad)
    bad = df.copy(); bad.loc[1, "req_idx"] = 0
    with pytest.raises(ValueError):
        validate(bad)
    bad = df.drop(columns=["t_rel"])
    with pytest.raises(ValueError):
        validate(bad)


def test_infinite_prefix_semantics():
    # req1 shares blocks 1,2 then diverges; block 3 later reappears after a miss -> prefix stops at miss
    df = frame(chain_session("a", [0, 1, 2], [8, 16, 16],
                             hashes=[[1, 2], [1, 2, 3, 4], [1, 9, 3, 4]]))
    r = cs.simulate(df, mode="infinite")
    assert r.hit_blocks.tolist() == [0, 2, 1]
    r2 = cs.simulate(df, mode="infinite", prefix=False)
    assert r2.hit_blocks.tolist() == [0, 2, 3]
    assert r.hit_tokens.tolist() == [0, 8, 4]
    assert cs.token_weighted_hit_ratio(r) == pytest.approx(12 / 40)


def test_session_vs_global_scope():
    rows = chain_session("a", [0], [8], hashes=[[1, 2]]) + chain_session("b", [5], [8], hashes=[[1, 2]])
    df = frame(rows)
    assert cs.simulate(df, scope="session").hit_blocks.tolist() == [0, 0]
    assert cs.simulate(df, scope="global").hit_blocks.tolist() == [0, 2]


def test_ttl_uses_idle_gap_with_end_refresh():
    # req0 at t=0 lasting 10 s; req1 at t=70 -> idle gap 60 s
    df = frame(chain_session("a", [0, 70], [8, 8], lat=[10, 1], hashes=[[1, 2], [1, 2]]))
    assert cs.simulate(df, mode="ttl", ttl_s=60).hit_blocks.tolist() == [0, 2]
    assert cs.simulate(df, mode="ttl", ttl_s=59).hit_blocks.tolist() == [0, 0]
    assert cs.simulate(df, mode="ttl", ttl_s=60, refresh="start").hit_blocks.tolist() == [0, 0]


def test_lru_capacity():
    # session touches A(1,2), B(3,4), A again: capacity 4 keeps both, capacity 2 evicts A
    df = frame(chain_session("a", [0, 1, 2], [8, 8, 8], hashes=[[1, 2], [3, 4], [1, 2]]))
    assert cs.simulate(df, mode="lru", capacity_blocks=4).hit_blocks.tolist() == [0, 0, 2]
    assert cs.simulate(df, mode="lru", capacity_blocks=2).hit_blocks.tolist() == [0, 0, 0]
    assert cs.simulate(df, mode="lru", capacity_blocks=3).hit_blocks.tolist() == [0, 0, 0]  # request-granular


def test_synthesize_logical_and_reported():
    df = frame(chain_session("a", [0, 1, 2, 3], [8, 12, 16, 6]))
    df["cached_tokens_reported"] = [0, 8, 0, 4]  # req2: deployed cache missed; req3: compaction
    lg = cs.synthesize_hash_ids(df, "logical", block_size=4)
    assert [len(x) for x in lg.hash_ids] == [2, 3, 4, 2]
    assert list(lg.hash_ids[1][:2]) == list(lg.hash_ids[0])
    assert list(lg.hash_ids[2][:3]) == list(lg.hash_ids[1])       # logical: full reuse despite reported 0
    assert list(lg.hash_ids[3][:1]) == list(lg.hash_ids[2][:1])   # shrink: reported 4 tokens = 1 block
    rp = cs.synthesize_hash_ids(df, "reported", block_size=4)
    assert len(set(rp.hash_ids[2]) & set(rp.hash_ids[1])) == 0
    r_inf = cs.simulate(lg, mode="infinite", block_size=4)
    assert r_inf.hit_blocks.tolist() == [0, 2, 3, 1]
    # on-the-fly synthesis gives the same answer, in both scopes
    for scope in ("session", "global"):
        r2 = cs.simulate(df, mode="infinite", synth="logical", block_size=4, scope=scope)
        assert r2.hit_blocks.tolist() == [0, 2, 3, 1]
    r3 = cs.simulate(df, mode="infinite", synth="reported", block_size=4)
    assert r3.hit_tokens.tolist() == [0, 8, 0, 4]


def test_summaries():
    rows = chain_session("a", [0, 1, 100], [8, 8, 8], gaps=[None, 0.5, 99], kinds=["user", "tool_result", "user"],
                         hashes=[[1, 2], [1, 2], [1, 2]])
    df = frame(rows)
    df["turn_idx"] = [0, 0, 1]
    r = cs.simulate(df)
    pos = cs.hit_by_step(df, r)
    assert pos.loc[0, "requests"] == 2 and pos.loc[1, "token_hit_ratio"] == 1.0
    gap = cs.hit_vs_gap(df, r, bins=[0, 1, 1000])
    assert gap.requests.tolist() == [1, 1]
    s = cs.summary(df, r)
    assert s["token_hit_ratio[tool_result]"] == 1.0
