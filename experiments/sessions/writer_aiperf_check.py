"""W7: load our Weka-format output with AIPerf's own loader and replay its timing rules. No server.

Runs in a virtual environment that has ``aiperf`` (0.14.0 was used), NOT in the project environment;
it imports nothing from ``agentgen``:

    <venv>/python experiments/sessions/writer_aiperf_check.py --dir <export dir> --out <report.json>

``<export dir>`` comes from ``python -m experiments.sessions.writer_validate --stage export``.

What runs here is AIPerf's code: ``WekaTraceLoader.load_dataset`` (pydantic validation of every
file) and ``convert_to_conversations`` (timestamp preflight, flattened-agent detection, turn
delays, SPAWN branches, SPAWN_JOIN prerequisites, ``validate_for_orchestrator_v1``). The tokenizer
is stubbed the way AIPerf's unit tests stub it (``tests/unit/dataset/loader/test_weka_trace.py``),
so prompt TEXT is not checked; timing and topology do not depend on it.

``simulate`` is OUR re-statement of the scheduler rules read from ``timing/branch_orchestrator.py``
and ``timing/strategies/agentic_replay.py`` (see WRITER_NOTES.md for the lines); it is applied to
the conversations AIPerf built, to show when each request would be issued.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import MagicMock


def make_run(models=("served-main", "served-sub"), basis="absolute", **dataset_kw):
    """A real BenchmarkRun, as ``make_weka_run`` in AIPerf's tests/unit/dataset/loader/conftest.py."""
    from aiperf.config import BenchmarkConfig, BenchmarkRun
    dataset = {"name": "default", "type": "file", "records": [{"text": "placeholder"}], "format": "weka_trace",
               "weka_nested_timestamp_basis": basis, **dataset_kw}
    cfg = BenchmarkConfig.model_validate({
        "models": list(models),
        "endpoint": {"urls": ["http://localhost:8000/v1/chat/completions"], "wait_for_model_timeout": 0},
        "datasets": [dataset],
        "phases": [{"name": "profiling", "type": "concurrency", "requests": 100, "concurrency": 1}],
        "tokenizer": {"name": "test-tok", "trust_remote_code": False},
        "runtime": {"ui": "simple"},
    })
    return BenchmarkRun(benchmark_id="agentgen-writer-check", cfg=cfg, artifact_dir=cfg.artifacts.dir, random_seed=0)


def stub_prompt_generator(loader) -> None:
    pg = MagicMock()
    pg._cache = {}
    pg._sample_tokens.side_effect = lambda n: [0] * n
    pg._tokenized_corpus = list(range(10000, 11000))
    pg._corpus_size = 1000
    state = {"h": 0}
    pg._hash_id_corpus_rng.reseed_for_hash_id.side_effect = lambda h: state.__setitem__("h", h)
    pg._hash_id_corpus_rng.randrange.side_effect = lambda n: state["h"] % n
    pg.tokenizer.decode.side_effect = lambda toks: f"<dec:{len(toks)}>"
    loader.prompt_generator = pg
    loader._tokenizer_name = "test-tok"
    loader._trust_remote_code = False
    loader._tokenizer_revision = None
    loader._block_size = 64


def load(path: Path, split: bool = True, basis: str = "absolute", **dataset_kw):
    """(traces by id, conversations) from AIPerf's file loader. ``basis=None`` -> the corpus heuristic ("auto")."""
    from aiperf.common import environment as env_mod
    from aiperf.dataset.loader.weka_trace import WekaTraceLoader
    env_mod.Environment.DATASET.WEKA_PARALLEL_WORKERS = 1       # serial path: the stub cannot cross processes
    env_mod.Environment.DATASET.WEKA_SPLIT_FLATTENED_AGENTS = split
    assert WekaTraceLoader.can_load(filename=path), f"AIPerf does not recognise {path} as a Weka trace"
    run = make_run(**dataset_kw) if basis is None else make_run(basis=basis, **dataset_kw)
    if basis is None:
        run.cfg.get_default_dataset().weka_nested_timestamp_basis = None
    loader = WekaTraceLoader(filename=str(path), run=run)
    stub_prompt_generator(loader)
    data = loader.load_dataset()
    convs = loader.convert_to_conversations(data)
    return data, convs


def graph(convs) -> dict:
    """What the scheduler sees: per conversation the turns (ms) and the SPAWN / JOIN wiring."""
    out = {}
    for c in convs:
        turns = []
        for t in c.turns:
            turns.append({
                "timestamp": t.timestamp, "delay": t.delay, "api_time_ms": t.api_time_ms, "model": t.model,
                "max_tokens": t.max_tokens, "branch_ids": list(t.branch_ids),
                "prerequisites": [(str(getattr(p.kind, "value", p.kind)), p.branch_id) for p in t.prerequisites],
                "input_kind": None if t.input_kind is None else str(getattr(t.input_kind, "value", t.input_kind)),
                "reset_context": bool(t.reset_context),
                "cache_blocks": (t.theoretical_prefix_cache_hit_blocks, t.theoretical_prefix_cache_total_blocks),
            })
        out[c.session_id] = {
            "parent": c.parent_conversation_id, "is_root": bool(c.is_root), "turns": turns,
            "branches": [{"id": b.branch_id, "children": list(b.child_conversation_ids),
                          "mode": str(getattr(b.mode, "value", b.mode)), "background": bool(b.is_background),
                          "start_timestamp_ms": b.start_timestamp_ms} for b in c.branches],
        }
    return out


def diff_graphs(a: dict, b: dict, ignore=()) -> dict:
    """Counts of differing items between two graphs (same session ids expected)."""
    d = {"conversations": (len(a), len(b)), "session_ids_equal": sorted(a) == sorted(b), "turn_fields": {},
         "branch_fields": {}, "turns": 0, "branches": 0}
    for sid in sorted(set(a) & set(b)):
        ta, tb = a[sid]["turns"], b[sid]["turns"]
        if len(ta) != len(tb):
            d["turn_fields"]["count"] = d["turn_fields"].get("count", 0) + 1
            continue
        for x, y in zip(ta, tb):
            d["turns"] += 1
            for k in x:
                if k not in ignore and x[k] != y[k]:
                    d["turn_fields"][k] = d["turn_fields"].get(k, 0) + 1
        ba, bb = a[sid]["branches"], b[sid]["branches"]
        if len(ba) != len(bb):
            d["branch_fields"]["count"] = d["branch_fields"].get("count", 0) + 1
            continue
        for x, y in zip(ba, bb):
            d["branches"] += 1
            for k in x:
                if k not in ignore and x[k] != y[k]:
                    d["branch_fields"][k] = d["branch_fields"].get(k, 0) + 1
    return d


def simulate(g: dict, service=None) -> dict:
    """Issue time (s) of every request under AIPerf's closed-loop (delay-driven) replay rules.

    ``service(session_id, turn_index, recorded_api_s) -> seconds``; default: the recorded ``api_time``.
    Rules (ours, from reading AIPerf 0.14.0):
      R1  turn k+1 of a conversation is issued ``delay`` after turn k returns
          (agentic_replay._dispatch_next_turn; request_rate.handle_credit_return).
      R2  a SPAWN branch declared on root turn k starts when turn k RETURNS; each child's first
          turn is issued max(0, child turn-0 timestamp - branch start_timestamp_ms) later
          (branch_orchestrator.intercept -> _spawn_children_and_register_gates, _child_dispatch_offset_ms).
      R3  if the branch start lies inside the recorded [timestamp, timestamp + api_time) of root turn k
          (api_time > 0), it starts when turn k is ISSUED, offsets measured from the turn's recorded
          timestamp (branch_orchestrator.on_credit_issued).
      R4  a turn with SPAWN_JOIN prerequisites is issued at max(previous return + delay, completion of
          the last child of those branches) (_maybe_suspend_parent, _arm_join_replay_deadline,
          PendingBranchJoin.can_release); a background branch gates nothing.
    """
    import heapq
    service = service or (lambda sid, k, api: api)
    issued: dict[tuple[str, int], float] = {}
    done_conv: dict[str, float] = {}
    events: list = []
    seq = [0]

    def push(t, kind, *args):
        seq[0] += 1
        heapq.heappush(events, (t, seq[0], kind, args))

    waiting: dict[tuple[str, int], dict] = {}      # gated turn -> {"ready": time or None, "need": set(children)}
    started_branches: set = set()

    def start_branch(sid, b, now, origin_ms):
        if (sid, b["id"]) in started_branches:
            return
        started_branches.add((sid, b["id"]))
        for ch in b["children"]:
            t0 = g[ch]["turns"][0]["timestamp"] if g[ch]["turns"] else None
            off = 0.0 if (t0 is None or origin_ms is None) else max(0.0, t0 - origin_ms) / 1000.0
            if g[ch]["turns"]:
                push(now + off, "issue", ch, 0)
            else:
                done_conv[ch] = now

    def children_of(sid, k):
        need = set()
        for _, bid in g[sid]["turns"][k]["prerequisites"]:
            for b in g[sid]["branches"]:
                if b["id"] == bid:
                    need.update(b["children"])
        return need

    def try_release(sid, k):
        w = waiting.get((sid, k))
        if w is None or w["ready"] is None or any(c not in done_conv for c in w["need"]):
            return
        del waiting[(sid, k)]
        push(max([w["ready"]] + [done_conv[c] for c in w["need"]]), "issue", sid, k)

    for sid, c in g.items():
        if c["is_root"] and c["turns"]:
            push(0.0, "issue", sid, 0)
    while events:
        now, _, kind, args = heapq.heappop(events)
        sid, k = args
        conv = g[sid]
        turn = conv["turns"][k]
        if kind == "issue":
            issued[(sid, k)] = now
            api = (turn["api_time_ms"] or 0.0) / 1000.0
            if conv["is_root"] and turn["api_time_ms"]:
                for b in conv["branches"]:
                    if b["id"] in turn["branch_ids"] and b["start_timestamp_ms"] is not None and \
                            b["start_timestamp_ms"] < turn["timestamp"] + turn["api_time_ms"]:
                        start_branch(sid, b, now, turn["timestamp"])                      # R3
            push(now + service(sid, k, api), "return", sid, k)
        else:
            for b in conv["branches"]:
                if b["id"] in turn["branch_ids"]:
                    start_branch(sid, b, now, b["start_timestamp_ms"])                    # R2
            if k + 1 < len(conv["turns"]):
                nxt = conv["turns"][k + 1]
                ready = now + (nxt["delay"] or 0.0) / 1000.0                               # R1
                need = children_of(sid, k + 1)
                if need:
                    waiting[(sid, k + 1)] = {"ready": ready, "need": need}                 # R4
                    try_release(sid, k + 1)
                else:
                    push(ready, "issue", sid, k + 1)
            else:
                done_conv[sid] = now
                for key in list(waiting):
                    try_release(*key)
    return {f"{sid}#{k}": round(t, 6) for (sid, k), t in sorted(issued.items(), key=lambda x: (x[1], x[0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import aiperf
    from importlib.metadata import version
    rep: dict = {"aiperf_version": version("aiperf"), "aiperf_path": str(Path(aiperf.__file__).parent)}

    # 1. real traces: the original files and ours must give AIPerf the same conversations
    graphs = {}
    for name in ("orig", "ours_exact", "ours_spawn", "ours_default"):
        data, convs = load(a.dir / name)
        graphs[name] = graph(convs)
        rep[name] = {"traces": len(data), "conversations": len(convs),
                     "turns": sum(len(c.turns) for c in convs),
                     "branches": sum(len(c.branches) for c in convs),
                     "join_prerequisites": sum(len(t.prerequisites) for c in convs for t in c.turns),
                     "background_branches": sum(b.is_background for c in convs for b in c.branches)}
    rep["orig_vs_ours_exact"] = diff_graphs(graphs["orig"], graphs["ours_exact"])
    rep["orig_vs_ours_spawn"] = diff_graphs(graphs["orig"], graphs["ours_spawn"])
    rep["orig_vs_ours_default"] = diff_graphs(graphs["orig"], graphs["ours_default"], ignore=("model",))
    # the corpus heuristic ("auto") must read our files as root-absolute time, as it does the original
    _, c_auto = load(a.dir / "ours_spawn", basis=None)
    rep["auto_basis_same_as_absolute"] = graph(c_auto) == graphs["ours_spawn"]
    # without chain detection: one conversation per root / per subagent entry
    for name in ("orig", "ours_exact"):
        _, c0 = load(a.dir / name, split=False)
        graphs[name + "_nosplit"] = graph(c0)
    rep["nosplit_orig_vs_ours_exact"] = diff_graphs(graphs["orig_nosplit"], graphs["ours_exact_nosplit"])

    # 2. worked example
    expected = json.loads((a.dir / "export.json").read_text(encoding="utf-8"))["expected"]
    examples = ("example", "example_first_request", "example_overlap")
    for name in examples:
        _, convs = load(a.dir / name)
        g = graph(convs)
        sim = simulate(g)
        exp = expected[name]
        rep[name] = {"graph": g, "issue_times_session": exp, "issue_times_recorded_latency": sim,
                     "same_calls": sorted(sim) == sorted(exp),
                     "same_order": [k for k, _ in sorted(sim.items(), key=lambda x: (x[1], x[0]))] ==
                                   [k for k, _ in sorted(exp.items(), key=lambda x: (x[1], x[0]))],
                     "max_abs_diff_s": max(abs(sim[k] - exp[k]) for k in exp),
                     "diff_s": {k: round(sim[k] - exp[k], 6) for k in exp if abs(sim[k] - exp[k]) > 1e-9},
                     "issue_times_2x_slower_server": simulate(g, lambda sid, k, api: 2 * api)}
        _, c0 = load(a.dir / name, split=False)
        rep[name]["conversations_without_chain_detection"] = sorted(graph(c0))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    small = {k: v for k, v in rep.items() if not k.startswith("example")}
    print(json.dumps(small, indent=1, default=str))
    for name in examples:
        print("==", name)
        for sid, c in rep[name]["graph"].items():
            print(" ", sid, "parent", c["parent"])
            for k, t in enumerate(c["turns"]):
                print(f"    turn {k}: t={t['timestamp']} delay={t['delay']} api={t['api_time_ms']} "
                      f"kind={t['input_kind']} branches={t['branch_ids']} prereq={t['prerequisites']}")
            for b in c["branches"]:
                print("    branch", b)
        print("  issue times per the Session:  ", rep[name]["issue_times_session"])
        print("  issue times, recorded latency:", rep[name]["issue_times_recorded_latency"])
        print("  same calls / same order / max |diff| s / diffs:", rep[name]["same_calls"], rep[name]["same_order"],
              rep[name]["max_abs_diff_s"], rep[name]["diff_s"])
        print("  issue times, 2x slower server:", rep[name]["issue_times_2x_slower_server"])


if __name__ == "__main__":
    main()
