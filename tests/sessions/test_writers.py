"""W7: writers (Weka trace, Mooncake, unified) and the Weka reader. Small hand-made sessions; one test
reads a slice of the real corpus when it is on disk. The AIPerf-side checks (its own loader) run in
a separate environment: experiments/sessions/writer_aiperf_check.py."""
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

import agentgen  # noqa: F401
from agentgen.ingest import weka as W
from agentgen.schema import validate
from agentgen.sessions import writers as WR
from agentgen.sessions.types import Call, Session, from_unified, to_unified
from experiments.sessions.writer_validate import (RAW, compare_trace, Tally, example_sessions, expected_issue_times,
                                                  frames_equal, model_lookup, sessions_equal, _canon)


def call(i, in_tokens, gap=0.0, lat=1.0, kind="unknown", out=10, h="auto", new=None, spawns=(), base=0):
    hid = list(range(base, base + math.ceil(in_tokens / 64))) if h == "auto" else h
    return Call(idx=i, kind=kind, gap_before_s=gap, latency_s=lat, in_tokens=in_tokens,
                new_tokens=in_tokens if new is None else new, out_tokens=out, hash_ids=hid, tool_category=None,
                spawns=list(spawns))


def records(sessions, **kw):
    st = {}
    return list(WR.weka_records(sessions, stats=st, **kw)), st


# ----------------------------------------------------------------------------- field mapping
def test_weka_fields_of_the_worked_example():
    ss = example_sessions()
    (r,), st = records(ss)
    assert WR.check_weka_record(r) == []
    assert (r["id"], r["models"], r["block_size"], r["hash_id_scope"]) == ("ex", ["agentgen-main"], 64, "local")
    assert set(r) == {"id", "models", "block_size", "hash_id_scope", "requests"}
    kinds = [q["type"] if q["type"] == "subagent" else "req" for q in r["requests"]]
    assert kinds == ["req", "req", "subagent", "subagent", "req", "req", "req"]     # entries right after the spawning call
    own = [q for q in r["requests"] if q["type"] != "subagent"]
    A, B = [q for q in r["requests"] if q["type"] == "subagent"]
    assert [q["t"] for q in own] == [0.0, 3.0, 7.5, 30.0, 35.0]
    assert [q["api_time"] for q in own] == [2.0, 4.0, 1.0, 3.0, 1.0]
    # AIPerf's delay before call k: max(0, t_k - t_{k-1} - api_{k-1}) is our gap
    gaps = [b["t"] - a["t"] - a["api_time"] for a, b in zip(own, own[1:])]
    assert gaps == pytest.approx([c.gap_before_s for c in ss[0].calls[1:]])
    assert "think_time" not in own[0] and [q["think_time"] for q in own[1:]] == [1.0, 0.5, 21.5, 2.0]
    assert all(q["type"] == "s" and q["in"] == 64 * len(q["hash_ids"]) for q in own)
    assert [q.get("input_types") for q in own] == [["text"], ["tool_result"], ["tool_result"], ["tool_result"], ["text"]]
    assert [q.get("stop") for q in own] == ["tool_use", "tool_use", "tool_use", "end_turn", "end_turn"]
    # subagent entries: marker at the end of the spawning call (7.0), children at their own start
    assert (A["agent_id"], B["agent_id"]) == ("A", "B") and A["t"] == B["t"] == 7.0
    assert [q["t"] for q in A["requests"]] == [7.4, 12.4, 17.9] and [q["t"] for q in B["requests"]] == [8.0, 20.0]
    assert A["duration_ms"] == 14900 and B["duration_ms"] == 19000          # last end - marker
    assert A["total_tokens"] == sum(c.in_tokens + c.out_tokens for c in ss[1].calls)
    assert (A["status"], A["subagent_type"], A["tool_use_count"], A["models"]) == ("completed", "Subagent", None, ["agentgen-main"])
    assert all(q["type"] == "n" and q["t"] >= A["t"] for q in A["requests"]) and A["requests"][0]["think_time"] == 0.0
    # join: the first later parent request with t >= marker + duration is call 3 for both
    for e in (A, B):
        end = e["t"] + e["duration_ms"] / 1000
        assert [q["t"] >= end for q in own[2:]] == [False, True, True]
    assert st["roots"] == 1 and st["subagents"] == 2 and st["requests"] == 10
    # corpus convention: the marker is the child's first request
    (r2,), _ = records(ss, marker_t="first_request")
    A2, B2 = [q for q in r2["requests"] if q["type"] == "subagent"]
    assert (A2["t"], B2["t"], A2["duration_ms"], B2["duration_ms"]) == (7.4, 8.0, 14500, 18000)
    # a child that starts while the spawning call is streaming keeps its own start as the marker
    (r3,), _ = records(example_sessions(a_start=5.0))
    A3, B3 = [q for q in r3["requests"] if q["type"] == "subagent"]
    assert (A3["t"], B3["t"]) == (5.0, 7.0) and A3["t"] < own[1]["t"] + own[1]["api_time"]
    assert expected_issue_times(ss)["ex::sa:B#1"] == 20.0


def test_model_names_and_hash_namespace():
    ns = 7 << 32
    root = Session("r", None, 0.0, {}, [call(0, 640, spawns=["r/k"]), call(1, 1280, gap=5.0)], {"model": "m-root"})
    kid = Session("r/k", "r", 2.0, {}, [call(0, 320, base=500)], {"models": ["m-kid"]})
    for s in (root, kid):
        for c in s.calls:
            c.hash_ids = np.asarray(c.hash_ids, dtype=np.int64) | ns          # one namespace: the ingest's form
    (r,), st = records([root, kid])
    assert r["models"] == ["m-kid", "m-root"] and st["hash_ids_local"] == 1
    assert r["requests"][0]["hash_ids"] == list(range(10)) and r["requests"][1]["requests"][0]["hash_ids"] == list(range(500, 505))
    assert all(isinstance(x, int) for x in r["requests"][0]["hash_ids"])
    (r,), _ = records([root, kid], model="X", subagent_model=lambda s, c: f"Y{c.idx}")
    assert r["models"] == ["X", "Y0"] and r["requests"][1]["models"] == ["Y0"]
    kid.calls[0].hash_ids = np.asarray([3, 4, 5, 6, (9 << 32) | 1], dtype=np.int64)        # ids of another namespace
    (r,), st = records([root, kid])
    assert st["hash_ids_kept"] == 1 and r["requests"][0]["hash_ids"][0] == ns
    with pytest.raises(ValueError, match="negative hash id"):
        kid.calls[0].hash_ids = [-1, 2, 3, 4, 5]
        records([root, kid])


# ----------------------------------------------------------------------------- reader round trips
@pytest.mark.parametrize("name", ["x.jsonl", "x.json", "xdir"])
def test_write_then_read_gives_the_sessions_back(tmp_path, name):
    ss = example_sessions(a_start=5.0)
    st = WR.write_weka(ss, tmp_path / name)
    assert st["layout"] == {"x.jsonl": "jsonl", "x.json": "file", "xdir": "dir"}[name]
    if name == "xdir":
        files = sorted(p.name for p in (tmp_path / name).iterdir())
        assert files == ["000000_ex.json"] and isinstance(json.loads((tmp_path / name / files[0]).read_text()), dict)
    back = WR.read_weka(tmp_path / name)
    assert [s.id for s in back] == ["ex", "ex/A", "ex/B"] and back[1].parent_id == "ex"
    assert all(sessions_equal(a, b) for a, b in zip(ss, back))
    assert back[0].calls[1].spawns == ["ex/A", "ex/B"] and [c.kind for c in back[1].calls] == ["subagent", "tool_result", "tool_result"]
    assert [c.kind for c in back[0].calls] == [c.kind for c in ss[0].calls]
    assert back[1].start_offset_s == 5.0 and back[0].provenance["block_size"] == 64
    # the unified frames agree as well (t_rel, t_root_rel, gaps)
    u1, u2 = to_unified(ss), to_unified(back)
    for c in ("session_id", "parent_session_id", "req_idx", "kind", "in_tokens", "out_tokens", "new_tokens"):
        assert u1[c].astype(object).tolist() == u2[c].astype(object).tolist(), c
    for c in ("t_rel", "t_root_rel", "gap_before_s", "latency_s"):
        np.testing.assert_allclose(u1[c].astype(float), u2[c].astype(float), atol=2e-6, err_msg=c)
    f = WR.read_weka(tmp_path / name, features=True)
    assert f[0].features["calls"] == 5
    dot = [Session("ex.k", "ex", 9.0, {}, [call(0, 64, base=9000)], {})]
    ss[0].calls[2].spawns = ["ex.k"]
    WR.write_weka(ss + dot, tmp_path / "dot.jsonl")
    b2 = WR.read_weka(tmp_path / "dot.jsonl")
    assert [s.id for s in b2] == ["ex", "ex/A", "ex/B", "ex.k"] and b2[0].calls[2].spawns == ["ex.k"]


def test_two_roots_in_one_json_file_is_refused(tmp_path):
    a = Session("a", None, 0.0, {}, [call(0, 64)])
    b = Session("b", None, 0.0, {}, [call(0, 64)])
    with pytest.raises(ValueError, match="exactly one root"):
        WR.write_weka([a, b], tmp_path / "x.json")
    assert WR.write_weka([a, b], tmp_path / "d")["roots"] == 2 and len(WR.read_weka(tmp_path / "d")) == 2


def raw_fixture():
    """Two traces in the corpus's own conventions (marker t = first inner t, list sorted by t)."""
    def q(t, n, api, typ="s", think=None, model="opus", out=5, base=0, ttft=None):
        d = {"t": t, "model": model, "in": 64 * n, "out": out, "hash_ids": list(range(base, base + n)), "api_time": api}
        if think is not None:
            d["think_time"] = think
        d["type"] = typ
        if ttft is not None:
            d["ttft"] = ttft
        return d

    def sub(aid, reqs):
        return {"t": reqs[0]["t"], "type": "subagent", "agent_id": aid, "subagent_type": "Subagent",
                "duration_ms": int(round((reqs[-1]["t"] + reqs[-1]["api_time"] - reqs[0]["t"]) * 1000)),
                "total_tokens": sum(x["in"] + x["out"] for x in reqs), "tool_use_count": None, "status": "completed",
                "requests": reqs, "models": sorted({x["model"] for x in reqs})}
    t1 = {"id": "T1", "models": ["haiku", "opus"], "block_size": 64, "hash_id_scope": "local", "requests": [
        q(0.0, 10, 1.979, ttft=0.5),
        q(0.249, 3, 0.4, think=0.0, base=900),                       # a side call that overlaps call 0 (negative gap)
        q(4.125, 12, 3.5, think=1.746),
        sub("subagent_001_aa", [q(5.5, 4, 2.0, "n", 0.0, "haiku", base=100), q(8.0, 6, 1.25, "n", 0.5, "haiku", base=100)]),
        sub("subagent_002_bb", [q(9.001, 5, 30.0, "n", 0.0, "opus", base=200)]),
        q(9.5, 14, 1.0, think=0.25),                                 # the parent goes on while 002 runs
        q(41.75, 20, 2.0, "n", think=2.749),
        sub("subagent_003_cc", [q(50.0, 2, 1.0, "n", 0.711, "haiku", base=300)]),      # no parent call after it
    ]}
    t2 = {"id": "T2", "models": ["opus"], "block_size": 64, "hash_id_scope": "local", "requests": [
        q(0.0, 1, 0.5, ttft=0.1), q(100.123, 2, 0.75, think=99.623)]}
    return [t1, t2]


def test_ingest_write_ingest_is_the_identity(tmp_path):
    raws = raw_fixture()
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raws), encoding="utf-8")
    df = W.load(tmp_path / "raw.jsonl", variant="full")
    ss = from_unified(df, features=False)
    assert sum(s.parent_id is not None for s in ss) == 3
    WR.write_weka(ss, tmp_path / "a.jsonl", marker_t="first_request", model=model_lookup(df))
    mine = [json.loads(ln) for ln in open(tmp_path / "a.jsonl", encoding="utf-8")]
    T = Tally()
    for r, m in zip(raws, mine):
        assert WR.check_weka_record(m) == []
        compare_trace(r, m, T)
    rows = {r["field"]: r for r in T.table()}
    lossy = {"root_request.ttft", "root_request.type", "root_request.think_time", "sub_request.think_time", "sub_request0.think_time"}
    for k, r in rows.items():
        if k not in lossy:
            assert r["differs"] == 0 and r["only_in_raw"] == 0 and r["only_in_ours"] == 0, (k, r)
    assert rows["root_request.ttft"]["only_in_raw"] == 2 and rows["root_request.type"]["differs"] == 1
    assert rows["trace.requests_order"]["exact"] == 2 and rows["subagent.duration_ms"]["exact"] == 3
    again = W.load(tmp_path / "a.jsonl", variant="full")
    assert frames_equal(df, again) == ["ttft_s"]                      # the only column our types do not carry
    # defaults (replay-faithful markers, placeholder model): the ingest reads the same frame but for the model
    WR.write_weka(ss, tmp_path / "b.jsonl")
    assert frames_equal(df, W.load(tmp_path / "b.jsonl", variant="full"), ignore=("model",)) == ["ttft_s"]
    b = json.loads(open(tmp_path / "b.jsonl", encoding="utf-8").readline())
    subs = {q["agent_id"]: q for q in b["requests"] if q["type"] == "subagent"}
    assert subs["subagent_001_aa"]["t"] == 5.5                         # starts inside call [4.125, 7.625): unchanged
    assert subs["subagent_002_bb"]["t"] == 7.625                       # after it: moved to the call's end
    assert subs["subagent_002_bb"]["duration_ms"] == 31376
    # and our reader agrees with ingest + from_unified
    back = WR.read_weka(tmp_path / "a.jsonl")
    assert all(sessions_equal(x, y) for x, y in zip(_canon(ss), back)) and len(back) == len(ss)


@pytest.mark.skipif(not RAW.exists(), reason="full Weka release not on disk")
def test_real_weka_slice_round_trip(tmp_path):
    lines = []
    with open(RAW, encoding="utf-8") as f:
        for ln in f:
            if len(ln) < 2_500_000 and '"type":"subagent"' in ln:
                lines.append(ln)
            if len(lines) == 2:
                break
    (tmp_path / "raw.jsonl").write_text("".join(lines), encoding="utf-8")
    df = W.load(tmp_path / "raw.jsonl", variant="full")
    ss = from_unified(df, features=False)
    st = WR.write_weka(ss, tmp_path / "a.jsonl", marker_t="first_request", model=model_lookup(df))
    assert st["t_clamped"] == st["hash_len_mismatch"] == st["anchored_by_time"] == 0 and st["subagents"] > 0
    T = Tally()
    for ln_raw, ln_mine in zip(lines, open(tmp_path / "a.jsonl", encoding="utf-8")):
        compare_trace(json.loads(ln_raw), json.loads(ln_mine), T)
    for r in T.table():
        if r["field"].split(".")[1] not in ("ttft", "type", "think_time"):
            assert r["differs"] == 0 and r["only_in_raw"] == 0 and r["only_in_ours"] == 0, r
    assert frames_equal(df, W.load(tmp_path / "a.jsonl", variant="full")) == ["ttft_s"]


# ----------------------------------------------------------------------------- what a Call may lack
def test_missing_hash_ids_error_simulate_empty(tmp_path):
    s = Session("g", None, 0.0, {}, [
        call(0, 1000, h=None), call(1, 1500, h=None, new=500), call(2, 1600, h=None, new=100),
        call(3, 400, h=None, new=300),                        # rewritten context: 100 tokens kept
        call(4, 450, h=None, new=50)])
    kid = Session("g/k", "g", 1.0, {}, [call(0, 200, h=None)])
    s.calls[0].spawns = ["g/k"]
    with pytest.raises(ValueError, match="without hash_ids"):
        WR.write_weka([s, kid], tmp_path / "x.jsonl")
    (r,), st = records([s, kid], missing_hash_ids="simulate")
    assert st["sessions_without_hash_ids"] == 2 and WR.check_weka_record(r) == []
    own = [q for q in r["requests"] if q["type"] != "subagent"]
    h = [q["hash_ids"] for q in own]
    assert [len(x) for x in h] == [16, 24, 25, 7, 8] == [math.ceil(q["in"] / 64) for q in own]
    assert h[1][:16] == h[0] and h[2][:24] == h[1]            # appended-to prompts keep the whole previous chain
    assert h[3][:1] == h[2][:1] and h[3][1] not in h[2]       # rewrite: floor(100 / 64) = 1 block kept
    assert h[4][:7] == h[3]
    kid_ids = r["requests"][1]["requests"][0]["hash_ids"]
    assert not set(kid_ids) & set(sum(h, []))                 # a simulated child shares nothing with its parent
    (r,), _ = records([s, kid], missing_hash_ids="empty")
    assert all(q["hash_ids"] == [] for q in r["requests"] if q["type"] != "subagent")
    assert [c.new_tokens for c in WR.read_weka(_dump(tmp_path, r))[0].calls] == [1000, 500, 100, 400, 50]


def _dump(tmp_path, r):
    p = tmp_path / "one.json"
    p.write_text(json.dumps(r), encoding="utf-8")
    return p


def test_latency_none_and_default_latency(tmp_path):
    s = Session("g", None, 0.0, {}, [call(0, 640, lat=None), call(1, 1280, gap=3.0, lat=None), call(2, 1920, gap=0.5, lat=2.0)])
    (r,), st = records([s])
    assert st["latency_missing"] == 2 and "api_time" not in r["requests"][0] and r["requests"][2]["api_time"] == 2.0
    assert [q["t"] for q in r["requests"]] == [0.0, 3.0, 3.5]          # unknown latency counts as 0, like to_unified
    back = WR.read_weka(_dump(tmp_path, r))[0]
    assert [c.latency_s for c in back.calls] == [None, None, 2.0] and [c.gap_before_s for c in back.calls] == [0.0, 3.0, 0.5]
    (r,), st = records([s], default_latency_s=4.0)
    assert st["latency_missing"] == 0 and [q["t"] for q in r["requests"]] == [0.0, 7.0, 11.5]
    assert [q["api_time"] for q in r["requests"]] == [4.0, 4.0, 2.0]


def test_overlapping_calls_keep_recorded_starts_and_bad_clocks_are_clamped():
    s = Session("g", None, 0.0, {}, [call(0, 640, lat=10.0), call(1, 64, gap=-9.0, lat=1.0), call(2, 1280, gap=8.5)])
    (r,), st = records([s])
    assert [q["t"] for q in r["requests"]] == [0.0, 1.0, 10.5] and st["t_clamped"] == 0
    assert [q["think_time"] for q in r["requests"][1:]] == [0.0, 8.5]
    s.calls[1].gap_before_s = -20.0                                    # would start before call 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        (r,), st = records([s])
    assert st["t_clamped"] == 1 and [q["t"] for q in r["requests"]][:2] == [0.0, 0.0] and any("t_clamped" in str(x.message) for x in w)
    assert WR.check_weka_record(r) == []


def test_structure_nested_orphans_duplicates_and_spawn_fallback():
    root = Session("r", None, 0.0, {}, [call(0, 640, lat=2.0), call(1, 1280, gap=10.0, lat=2.0), call(2, 1920, gap=50.0)])
    kid = Session("r/k", "r", 3.0, {}, [call(0, 320, base=100, lat=5.0, spawns=["r/k/g"])])
    grand = Session("r/k/g", "r/k", 13.0, {}, [call(0, 128, base=200)])
    (r,), st = records([root, kid, grand])
    # nobody lists r/k in spawns: anchored on the last root call that started before it; the grandchild is flattened
    assert st["anchored_by_time"] == 1 and st["nested_flattened"] == 1 and WR.check_weka_record(r) == []
    seq = [q.get("agent_id", "req") for q in r["requests"]]
    assert seq == ["req", "k", "req", "k/g", "req"]
    assert r["requests"][1]["t"] == 2.0 and r["requests"][3]["t"] == 13.0
    with pytest.raises(ValueError, match="not among the sessions"):
        records([root, grand])
    with pytest.raises(ValueError, match="duplicate session id"):
        records([root, root])
    twin = Session("k", "r", 4.0, {}, [call(0, 64, base=300)])
    other = Session("r/k", "r", 4.0, {}, [call(0, 64, base=300)])
    with pytest.raises(ValueError, match="duplicate subagent id"):      # "k" and "r/k" both become agent_id "k"
        records([root, kid, grand, twin])
    with pytest.raises(ValueError, match="duplicate session id"):
        records([root, kid, other])
    # a child id that is not "<root>/x" is kept whole as agent_id and comes back unchanged
    dot = Session("r.c0", "r", 4.0, {}, [call(0, 64, base=300)])
    (r,), _ = records([root, dot])
    assert r["requests"][1]["agent_id"] == "r.c0"
    # sessions without calls are skipped
    empty = Session("r/e", "r", 1.0, {}, [])
    assert records([root, empty])[1]["subagents"] == 0 and records([Session("z", None, 0.0, {}, [])])[0] == []


def test_check_weka_record_catches_what_aiperf_rejects():
    (r,), _ = records(example_sessions())
    assert WR.check_weka_record(r) == []
    bad = json.loads(json.dumps(r)); bad["requests"][0]["kind"] = "user"
    assert any("not in the schema" in e for e in WR.check_weka_record(bad))
    bad = json.loads(json.dumps(r)); bad["requests"][2]["requests"][0]["t"] = 1.0
    assert any("before its marker" in e for e in WR.check_weka_record(bad))
    bad = json.loads(json.dumps(r)); bad["hash_id_scope"] = "global"
    assert any("hash_id_scope" in e for e in WR.check_weka_record(bad))
    bad = json.loads(json.dumps(r)); bad["requests"][3]["agent_id"] = "A"
    assert any("duplicate agent_id" in e for e in WR.check_weka_record(bad))
    bad = json.loads(json.dumps(r)); bad["requests"][1]["t"] = -1.0; del bad["requests"][0]["model"]
    errs = WR.check_weka_record(bad)
    assert any("t must be finite" in e for e in errs) and any("missing model" in e for e in errs)
    bad = json.loads(json.dumps(r)); bad["requests"] = bad["requests"][2:3] + bad["requests"][:2]
    assert any("no parent request before it" in e for e in WR.check_weka_record(bad))


# ----------------------------------------------------------------------------- mooncake, unified
def test_mooncake(tmp_path):
    ex = example_sessions()
    other = Session("o", None, 0.0, {}, [call(0, 640, base=5000), call(1, 1280, gap=1.0, base=5000, new=640)])
    rows = lambda p: [json.loads(ln) for ln in open(p, encoding="utf-8")]  # noqa: E731
    n = WR.write_mooncake(ex + [other], tmp_path / "m.jsonl")
    m = rows(tmp_path / "m.jsonl")
    assert n == len(m) == 12 and all(list(x) == ["timestamp", "input_length", "output_length", "hash_ids", "session_id"] for x in m)
    ts = [x["timestamp"] for x in m]
    assert ts == sorted(ts) and all(isinstance(t, int) for t in ts)
    by = lambda sid: [x["timestamp"] for x in m if x["session_id"] == sid]  # noqa: E731
    assert by("ex") == [0, 3000, 7500, 30000, 35000] and by("ex/A") == [7400, 12400, 17900] and by("o") == [0, 2000]   # default: all roots at 0
    assert m[0]["input_length"] == 64 * len(m[0]["hash_ids"])
    WR.write_mooncake(ex + [other], tmp_path / "m2.jsonl", start_times=[10.0, 0.5])
    m = rows(tmp_path / "m2.jsonl")
    assert by("ex") == [10000, 13000, 17500, 40000, 45000] and by("ex/B") == [18000, 30000] and by("o") == [500, 2500]
    WR.write_mooncake(ex + [other], tmp_path / "m3.jsonl", start_times={"ex": 1.0, "o": 2.0})
    m = rows(tmp_path / "m3.jsonl")
    assert by("ex")[0] == 1000 and by("o")[0] == 2000
    with pytest.raises(ValueError, match="2 root sessions"):
        WR.write_mooncake(ex + [other], tmp_path / "m4.jsonl", start_times=[0.0])
    for c in other.calls:
        c.hash_ids = None
    with pytest.raises(ValueError, match="without hash_ids"):
        WR.write_mooncake([other], tmp_path / "m5.jsonl")
    WR.write_mooncake([other], tmp_path / "m5.jsonl", missing_hash_ids="omit")
    assert "hash_ids" not in rows(tmp_path / "m5.jsonl")[0]
    WR.write_mooncake(ex + [other], tmp_path / "m6.jsonl", missing_hash_ids="simulate")
    m = rows(tmp_path / "m6.jsonl")
    o = [x["hash_ids"] for x in m if x["session_id"] == "o"]
    assert o[1][:10] == o[0] and min(o[0]) >= 1 << 32            # second root: its own id namespace


def test_unified(tmp_path):
    ex = example_sessions()
    assert WR.write_unified(ex, tmp_path / "u.parquet") == 10
    u = pd.read_parquet(tmp_path / "u.parquet")
    from agentgen.schema import coerce
    validate(coerce(u))
    assert u["t_abs"].isna().all() and u["session_id"].nunique() == 3
    assert u.loc[u["session_id"] == "ex/A", "t_root_rel"].tolist() == pytest.approx([7.4, 12.4, 17.9])
    assert len(u["hash_ids"].iloc[0]) == 40


# ----------------------------------------------------------------------------- generated sessions
def test_generated_sessions_without_hash_ids_or_children(tmp_path):
    from agentgen.sessions import generate as G
    from tests.sessions.test_calls import make_frame
    model = G.fit(make_frame(80))
    ss = G.generate_sessions(model, 6, seed=0)
    assert all(c.hash_ids is None for s in ss for c in s.calls)       # today's generator: no prefix structure yet
    with pytest.raises(ValueError, match="missing_hash_ids"):
        WR.write_weka(ss, tmp_path / "g.jsonl")
    st = WR.write_weka(ss, tmp_path / "g.jsonl", missing_hash_ids="simulate")
    assert st["roots"] == 6 and st["subagents"] == 0 and st["sessions_without_hash_ids"] == 6
    recs = [json.loads(ln) for ln in open(tmp_path / "g.jsonl", encoding="utf-8")]
    assert all(WR.check_weka_record(r) == [] for r in recs)
    for r, s in zip(recs, ss):
        t = [q["t"] for q in r["requests"]]
        assert t == sorted(t) and [q["in"] for q in r["requests"]] == [c.in_tokens for c in s.calls]
        assert all(len(q["hash_ids"]) == max(1, math.ceil(q["in"] / 64)) for q in r["requests"])
    back = WR.read_weka(tmp_path / "g.jsonl")
    for a, b in zip(ss, back):
        assert [c.kind for c in a.calls] == [c.kind for c in b.calls]
        np.testing.assert_allclose([c.gap_before_s for c in a.calls], [c.gap_before_s for c in b.calls], atol=2e-6)
    assert WR.write_mooncake(ss, tmp_path / "g_m.jsonl", missing_hash_ids="simulate") == sum(len(s.calls) for s in ss)
    assert WR.write_unified(ss, tmp_path / "g.parquet") == sum(len(s.calls) for s in ss)
