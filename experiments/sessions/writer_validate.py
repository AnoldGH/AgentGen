"""W7 validation: writers (``agentgen.sessions.writers``). Findings: WRITER_NOTES.md.

    python -m experiments.sessions.writer_validate --stage roundtrip   # all 393 real roots, field by field
    python -m experiments.sessions.writer_validate --stage parquet     # same, starting from the parquet
    python -m experiments.sessions.writer_validate --stage export --dest <dir outside the repo>
    python -m experiments.sessions.writer_validate --stage generated   # generate.fit / generate_sessions

``roundtrip``: raw line -> ``ingest.weka.load`` -> ``from_unified`` -> ``write_weka`` -> (a) compare
with the raw JSON for every key the corpus has, (b) ``ingest.weka.load`` again and compare frames.
Streams the corpus in chunks of roots (the full frame holds about 2.7 GB of hash ids).
``export`` writes the directories that ``writer_aiperf_check.py`` loads with AIPerf itself (that
script runs in a separate virtual environment, see WRITER_NOTES.md).
Outputs in ``out/writer/``.
"""
from __future__ import annotations

import argparse
import collections
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import agentgen  # noqa: F401
from agentgen.ingest import weka as W
from agentgen.ingest.common import PROCESSED, raw_dir
from agentgen.sessions import writers as WR
from agentgen.sessions.types import Call, Session, from_unified

OUT = Path(__file__).resolve().parent / "out" / "writer"
RAW = raw_dir("weka_full") / "traces.jsonl"
REQ_FIELDS = ("t", "type", "model", "in", "out", "hash_ids", "api_time", "think_time", "ttft",
              "input_types", "output_types", "stop")
SUB_FIELDS = ("t", "agent_id", "subagent_type", "duration_ms", "total_tokens", "tool_use_count", "status",
              "models", "tool_tokens", "system_tokens")
TOP_FIELDS = ("id", "models", "block_size", "hash_id_scope", "tool_tokens", "system_tokens", "totals")


# ------------------------------------------------------------------------------ comparison
class Tally:
    """Per (scope, field): how often the raw value is present, reproduced exactly, and the error otherwise."""

    def __init__(self):
        self.n = collections.Counter()
        self.err = collections.defaultdict(list)
        self.examples = {}

    def cmp(self, scope: str, field: str, raw: dict, mine: dict, ctx=None):
        k = f"{scope}.{field}"
        a, b = raw.get(field, "<absent>"), mine.get(field, "<absent>")
        if a == "<absent>" and b == "<absent>":
            return
        self.n[k, "raw_present" if a != "<absent>" else "raw_absent"] += 1
        if a == "<absent>" or b == "<absent>":
            self.n[k, "only_in_raw" if b == "<absent>" else "only_in_ours"] += 1
        elif a == b:
            self.n[k, "exact"] += 1
        else:
            self.n[k, "differs"] += 1
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
                self.err[k].append(float(b) - float(a))
            self.examples.setdefault(k, (ctx, a if not isinstance(a, list) else a[:6], b if not isinstance(b, list) else b[:6]))

    def table(self) -> list[dict]:
        rows = []
        for k in sorted({k for k, _ in self.n}):
            r = {"field": k}
            for c in ("raw_present", "exact", "differs", "only_in_raw", "only_in_ours"):
                r[c] = int(self.n[k, c])
            e = np.abs(np.array(self.err.get(k, []), dtype=float))
            if e.size:
                r.update(err_n=int(e.size), err_max=float(e.max()), err_med=float(np.median(e)),
                         err_p99=float(np.quantile(e, 0.99)), within_1e6=int((e <= 1e-6).sum()),
                         within_1ms=int((e <= 1.0005e-3).sum()))
            if k in self.examples:
                r["example"] = repr(self.examples[k])[:200]
            rows.append(r)
        return rows


def compare_trace(raw: dict, mine: dict, T: Tally) -> None:
    for f in TOP_FIELDS:
        T.cmp("trace", f, raw, mine, raw["id"])
    ra, mi = raw["requests"], mine["requests"]
    sig = lambda q: ("sub", q["agent_id"]) if q["type"] == "subagent" else ("req",)  # noqa: E731
    T.n["trace.requests_order", "raw_present"] += 1
    same = len(ra) == len(mi) and all(sig(a) == sig(b) for a, b in zip(ra, mi))
    T.n["trace.requests_order", "exact" if same else "differs"] += 1
    if not same:
        T.examples.setdefault("trace.requests_order", (raw["id"],))
    own_r = [q for q in ra if q["type"] != "subagent"]
    own_m = [q for q in mi if q["type"] != "subagent"]
    assert len(own_r) == len(own_m), raw["id"]
    for j, (a, b) in enumerate(zip(own_r, own_m)):
        for f in REQ_FIELDS:
            T.cmp("root_request", f, a, b, (raw["id"], j))
    sub_m = {q["agent_id"]: q for q in mi if q["type"] == "subagent"}
    for a in (q for q in ra if q["type"] == "subagent"):
        b = sub_m[a["agent_id"]]
        for f in SUB_FIELDS:
            T.cmp("subagent", f, a, b, (raw["id"], a["agent_id"]))
        assert len(a["requests"]) == len(b["requests"])
        for j, (x, y) in enumerate(zip(a["requests"], b["requests"])):
            for f in REQ_FIELDS:
                T.cmp("sub_request" if j else "sub_request0", f, x, y, (raw["id"], a["agent_id"], j))
                if j == 0 and f != "think_time":
                    T.cmp("sub_request", f, x, y, (raw["id"], a["agent_id"], j))


def frames_equal(a: pd.DataFrame, b: pd.DataFrame, ignore=()) -> list[str]:
    """Column names whose values differ between two ingest frames (same row order expected)."""
    bad = []
    if len(a) != len(b):
        return [f"row count {len(a)} != {len(b)}"]
    for c in a.columns:
        if c in ignore:
            continue
        if c == "hash_ids":
            if not all(np.array_equal(x, y) for x, y in zip(a[c], b[c])):
                bad.append(c)
            continue
        x, y = a[c], b[c]
        ok = ((x == y) | (x.isna() & y.isna())).fillna(False)
        if not bool(ok.all()) or str(x.dtype) != str(y.dtype):
            bad.append(c)
    return bad


def model_lookup(df: pd.DataFrame):
    d = df.sort_values(["session_id", "req_idx"], kind="stable")
    m = {sid: g.tolist() for sid, g in d.groupby("session_id", sort=False)["model"]}
    return lambda s, c: m[s.id][c.idx]


def chunks(path: Path, size: int, limit: int | None = None):
    buf = []
    with open(path, encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if limit is not None and i >= limit:
                break
            buf.append(ln)
            if len(buf) == size:
                yield buf
                buf = []
    if buf:
        yield buf


# ------------------------------------------------------------------------------ stages
def stage_roundtrip(limit: int | None, size: int = 20) -> dict:
    """raw -> ingest -> Session -> write_weka -> {compare with raw, ingest again}; whole corpus."""
    T_exact, T_def = Tally(), Tally()
    frame_bad = collections.Counter()
    tot = collections.Counter()
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for ci, lines in enumerate(chunks(RAW, size, limit)):
            (tmp / "raw.jsonl").write_text("".join(lines), encoding="utf-8")
            df = W.load(tmp / "raw.jsonl", variant="full")
            sessions = from_unified(df, features=False)
            # (1) corpus conventions + the recorded model names: everything our types can carry
            st = WR.write_weka(sessions, tmp / "a.jsonl", marker_t="first_request", model=model_lookup(df))
            # (2) defaults: no model names, replay-faithful subagent markers
            WR.write_weka(sessions, tmp / "b.jsonl")
            raws = [json.loads(ln) for ln in lines]
            for name, T in (("a", T_exact), ("b", T_def)):
                mine = [json.loads(ln) for ln in open(tmp / f"{name}.jsonl", encoding="utf-8")]
                assert [m["id"] for m in mine] == [r["id"] for r in raws]
                for r, m in zip(raws, mine):
                    assert WR.check_weka_record(m) == [], (r["id"], WR.check_weka_record(m)[:3])
                    compare_trace(r, m, T)
            for name, ign in (("a", ()), ("b", ("model",))):
                df2 = W.load(tmp / f"{name}.jsonl", variant="full")
                for c in frames_equal(df, df2, ignore=ign):
                    frame_bad[name, c] += 1
            # (3) our reader gives the sessions back
            back = WR.read_weka(tmp / "a.jsonl")
            tot["read_weka_sessions_equal"] += sum(sessions_equal(x, y) for x, y in zip(_canon(sessions), back))
            tot["roots"] += st["roots"]
            tot["subagents"] += st["subagents"]
            tot["requests"] += st["requests"]
            tot["sessions"] += len(sessions)
            tot["rows"] += len(df)
            for k in ("t_clamped", "hash_len_mismatch", "anchored_by_time", "child_before_spawn_call", "hash_ids_kept"):
                tot[k] += st[k]
            print(f"chunk {ci}: roots {tot['roots']} requests {tot['requests']} ({time.time() - t0:.0f}s)", flush=True)
    return {"totals": dict(tot), "exact_mode": T_exact.table(), "default_mode": T_def.table(),
            "reingest_columns_differing": {f"{a}:{c}": int(n) for (a, c), n in frame_bad.items()}}


def _canon(sessions: list[Session]) -> list[Session]:
    """Root first, then its children in file order: the order ``read_weka`` returns."""
    kids = collections.defaultdict(list)
    for s in sessions:
        if s.parent_id is not None:
            kids[s.parent_id].append(s)
    out = []
    for s in sessions:
        if s.parent_id is None:
            out.append(s)
            out.extend(sorted(kids[s.id], key=lambda c: (c.start_offset_s, c.id)))
    return out


def sessions_equal(a: Session, b: Session, tol: float = 2e-6) -> bool:
    if (a.id, a.parent_id, len(a.calls)) != (b.id, b.parent_id, len(b.calls)) or abs(a.start_offset_s - b.start_offset_s) > tol:
        return False
    for x, y in zip(a.calls, b.calls):
        if (x.idx, x.kind, x.in_tokens, x.new_tokens, x.out_tokens, x.compaction, sorted(x.spawns)) != \
                (y.idx, y.kind, y.in_tokens, y.new_tokens, y.out_tokens, y.compaction, sorted(y.spawns)):
            return False
        if abs(x.gap_before_s - y.gap_before_s) > tol or x.latency_s != y.latency_s:
            return False
        hx, hy = np.asarray(x.hash_ids) & 0xFFFFFFFF, np.asarray(y.hash_ids) & 0xFFFFFFFF
        if not np.array_equal(hx, hy):
            return False
    return True


def stage_parquet(n_roots: int = 12) -> dict:
    """The same round trip starting from data/processed/weka_full.parquet (first ``n_roots`` raw lines)."""
    lines = next(chunks(RAW, n_roots))
    raws = [json.loads(ln) for ln in lines]
    ids = [r["id"] for r in raws]
    import pyarrow.dataset as pads
    ds = pads.dataset(PROCESSED / "weka_full.parquet")
    f = pads.field("session_id")
    expr = None
    for i in ids:
        e = (f == i) | ((f > i + "/") & (f < i + "0"))     # "<id>/..." children: "/" < x < "0"
        expr = e if expr is None else expr | e
    df = ds.to_table(filter=expr).to_pandas()
    from agentgen.schema import coerce
    df = coerce(df)
    order = {i: k for k, i in enumerate(ids)}
    df["_r"] = df["session_id"].str.split("/").str[0].map(order)
    df = df.sort_values(["_r", "session_id", "req_idx"], kind="stable").drop(columns="_r").reset_index(drop=True)
    T = Tally()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "raw.jsonl").write_text("".join(lines), encoding="utf-8")
        ing = W.load(tmp / "raw.jsonl", variant="full")
        ing = ing.sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True)
        dfp = df.sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True)
        parquet_vs_ingest = frames_equal(ing[[c for c in ing.columns]], dfp[[c for c in ing.columns]])
        sessions = from_unified(df, features=False)
        by_root = collections.defaultdict(list)
        for s in sessions:
            by_root[s.id.split("/")[0]].append(s)
        sessions = [s for i in ids for s in by_root[i]]
        WR.write_weka(sessions, tmp / "a.jsonl", marker_t="first_request", model=model_lookup(df))
        mine = [json.loads(ln) for ln in open(tmp / "a.jsonl", encoding="utf-8")]
        for r, m in zip(raws, mine):
            compare_trace(r, m, T)
        again = W.load(tmp / "a.jsonl", variant="full").sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True)
        reingest = frames_equal(ing, again)
    return {"roots": len(ids), "rows": int(len(df)), "parquet_vs_ingest_columns_differing": parquet_vs_ingest,
            "reingest_columns_differing": reingest, "fields": T.table()}


def example_sessions(a_start: float = 7.4) -> list[Session]:
    """One root, five calls; call 1 spawns a batch of two subagents; they are joined by call 3.

    Times in seconds (latency known everywhere):
      root  c0 [0, 2)   c1 [3, 7)   c2 [7.5, 8.5)   c3 [30, 33)   c4 [35, 36)
      A     starts 7.4 (0.4 s after c1's response), 3 calls [7.4, 11.4) [12.4, 17.4) [17.9, 21.9)
      B     starts 8.0 (1.0 s after c1's response), 2 calls [8, 18) [20, 26)
    c2 runs while A and B are alive (the parent does not wait for them); c3 starts 4 s after B, the
    last child, has ended. ``a_start=5.0`` gives the variant where A starts while c1 is still
    streaming ([3, 7)).
    """
    def chain(n0, grow, base):
        out, n = [], n0
        for g in grow:
            n += g
            out.append(list(range(base, base + n)))
        return out
    hr = chain(40, [0, 6, 2, 30, 4], 0)
    ha = chain(10, [0, 5, 5], 1000)
    hb = chain(12, [0, 8], 2000)
    mk = lambda i, kind, gap, lat, h, new, out, spawns=(): Call(  # noqa: E731
        idx=i, kind=kind, gap_before_s=gap, latency_s=lat, in_tokens=64 * len(h), new_tokens=new, out_tokens=out,
        hash_ids=h, tool_category=None, spawns=list(spawns))
    root = Session("ex", None, 0.0, {}, [
        mk(0, "user", 0.0, 2.0, hr[0], 64 * 40, 100),
        mk(1, "tool_result", 1.0, 4.0, hr[1], 64 * 6, 300, ["ex/A", "ex/B"]),
        mk(2, "tool_result", 0.5, 1.0, hr[2], 64 * 2, 50),
        mk(3, "tool_result", 21.5, 3.0, hr[3], 64 * 30, 400),
        mk(4, "user", 2.0, 1.0, hr[4], 64 * 4, 80)], {"block_size": 64})
    a = Session("ex/A", "ex", a_start, {}, [
        mk(0, "subagent", 0.0, 4.0, ha[0], 640, 60),
        mk(1, "tool_result", 1.0, 5.0, ha[1], 320, 60),
        mk(2, "tool_result", 0.5, 4.0, ha[2], 320, 200)], {"block_size": 64})
    b = Session("ex/B", "ex", 8.0, {}, [
        mk(0, "subagent", 0.0, 10.0, hb[0], 768, 70),
        mk(1, "tool_result", 2.0, 6.0, hb[1], 512, 150)], {"block_size": 64})
    return [root, a, b]


def expected_issue_times(sessions: list[Session]) -> dict:
    """When each call starts according to the sessions themselves; keys as AIPerf names the conversations."""
    out = {}
    for s in sessions:
        t, _ = WR.session_starts(s)
        root = s.id.split("/")[0]
        sid = s.id if s.parent_id is None else f"{root}::sa:{s.id[len(root) + 1:]}"
        for k, x in enumerate(t):
            out[f"{sid}#{k}"] = round(float(s.start_offset_s if s.parent_id else 0.0) + float(x), 6)
    return out


def stage_export(dest: Path, n_roots: int = 30) -> dict:
    """Directories for ``writer_aiperf_check.py`` (AIPerf's file loader wants one ``.json`` per trace)."""
    dest.mkdir(parents=True, exist_ok=True)
    # roots with subagents and a moderate size, so that AIPerf's reconstruction stays fast
    picked = []
    with open(RAW, encoding="utf-8") as f:
        for ln in f:
            if len(ln) < 6_000_000 and '"type":"subagent"' in ln:
                picked.append(ln)
                if len(picked) == n_roots:
                    break
    raws = [json.loads(ln) for ln in picked]
    (dest / "orig").mkdir(exist_ok=True)
    for i, (r, ln) in enumerate(zip(raws, picked)):
        (dest / "orig" / f"{i:06d}_{r['id']}.json").write_text(ln.strip(), encoding="utf-8")
    (dest / "raw.jsonl").write_text("".join(picked), encoding="utf-8")
    df = W.load(dest / "raw.jsonl", variant="full")
    sessions = from_unified(df, features=False)
    out = {"roots": [r["id"] for r in raws]}
    out["ours_exact"] = WR.write_weka(sessions, dest / "ours_exact", marker_t="first_request", model=model_lookup(df))
    out["ours_spawn"] = WR.write_weka(sessions, dest / "ours_spawn", model=model_lookup(df))
    out["ours_default"] = WR.write_weka(sessions, dest / "ours_default")
    ex = example_sessions()
    out["example"] = WR.write_weka(ex, dest / "example")
    out["example_first_request"] = WR.write_weka(ex, dest / "example_first_request", marker_t="first_request")
    WR.write_weka(ex, dest / "example.jsonl")
    exo = example_sessions(a_start=5.0)
    out["example_overlap"] = WR.write_weka(exo, dest / "example_overlap")
    out["expected"] = {"example": expected_issue_times(ex), "example_first_request": expected_issue_times(ex),
                       "example_overlap": expected_issue_times(exo)}
    out["mooncake_rows"] = WR.write_mooncake(sessions, dest / "mooncake_real.jsonl",
                                             start_times=np.arange(len(raws)) * 60.0)
    WR.write_mooncake(ex, dest / "mooncake_example.jsonl")
    (dest / "export.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def stage_generated(dest: Path | None, n: int = 20) -> dict:
    """Sessions from ``generate.fit`` / ``generate_sessions`` through all three writers."""
    from agentgen.sessions import generate as G
    from .evaluate import load
    train = load("tracelab")
    keep = train["session_id"].drop_duplicates().iloc[:1500]          # a slice is enough to exercise the writers
    model = G.fit(train[train["session_id"].isin(keep)])
    ss = G.generate_sessions(model, n, seed=0)
    info = {"sessions": len(ss), "calls": sum(len(s.calls) for s in ss),
            "with_hash_ids": sum(all(c.hash_ids is not None for c in s.calls) for s in ss),
            "with_children": sum(bool(c.spawns) for s in ss for c in s.calls),
            "latency_none": sum(c.latency_s is None for s in ss for c in s.calls),
            "kinds": dict(collections.Counter(c.kind for s in ss for c in s.calls))}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) if dest is None else dest
        d.mkdir(parents=True, exist_ok=True)
        try:
            WR.write_weka(ss, d / "gen_strict.jsonl")
            info["default_missing_hash_ids"] = "written (sessions carry hash ids)"
        except ValueError as e:
            info["default_missing_hash_ids"] = f"ValueError: {str(e)[:120]}..."
        info["weka"] = WR.write_weka(ss, d / "gen_weka", missing_hash_ids="simulate")
        WR.write_weka(ss, d / "gen_weka.jsonl", missing_hash_ids="simulate")
        back = WR.read_weka(d / "gen_weka.jsonl")
        info["read_back_equal"] = sum(
            (a.id, [c.in_tokens for c in a.calls], [c.out_tokens for c in a.calls], [c.kind for c in a.calls]) ==
            (b.id, [c.in_tokens for c in b.calls], [c.out_tokens for c in b.calls], [c.kind for c in b.calls])
            and np.allclose([c.gap_before_s for c in a.calls], [c.gap_before_s for c in b.calls], atol=2e-6)
            for a, b in zip(ss, back))
        info["mooncake_rows"] = WR.write_mooncake(ss, d / "gen_mooncake.jsonl", missing_hash_ids="simulate",
                                                  start_times=np.arange(len(ss)) * 30.0)
        info["unified_rows"] = WR.write_unified(ss, d / "gen_unified.parquet")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["roundtrip", "parquet", "export", "generated"])
    ap.add_argument("--limit", type=int, default=None, help="roundtrip: only the first N roots")
    ap.add_argument("--dest", type=Path, default=None, help="export / generated: output directory")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "roundtrip":
        res = stage_roundtrip(a.limit)
    elif a.stage == "parquet":
        res = stage_parquet()
    elif a.stage == "export":
        if a.dest is None:
            raise SystemExit("--dest is required (a directory outside the repository)")
        res = stage_export(a.dest)
    else:
        res = stage_generated(a.dest)
    name = a.stage + ("" if a.limit is None else f"_first{a.limit}")
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()
