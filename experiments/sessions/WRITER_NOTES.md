# W7: writers for replay harnesses (`agentgen/sessions/writers.py`)

Built: `write_weka`, `read_weka`, `write_mooncake`, `write_unified`, `check_weka_record`, `simulated_chain`.
Tests: `tests/sessions/test_writers.py` (16). Scripts: `experiments/sessions/writer_validate.py` (project
environment) and `experiments/sessions/writer_aiperf_check.py` (runs in a separate virtual environment
that has AIPerf). Outputs: `experiments/sessions/out/writer/` (`roundtrip.json`, `parquet.json`,
`generated.json`, `export.json`, and `aiperf_check.json`, the report of the AIPerf-side script).

AIPerf version everything below refers to: **0.14.0** from PyPI, installed with `pip install aiperf`
into a throwaway venv outside the repository (Windows 11, Python 3.11; the install and the loader work
on this machine). Source paths are relative to `site-packages/aiperf/`. The GitHub head of
2026-11-27 (`1ae9bd6`) has the same `weka_trace.py`; `weka_trace_models.py` differs only by a
validator that shares equal hash-id objects.

## 1. Summary

- Our output is accepted by AIPerf's own Weka loader, and for real sessions AIPerf builds **the same
  conversations from our file as from the original file**: same session ids, turn timestamps, delays,
  models, `max_tokens`, SPAWN branches, SPAWN_JOIN prerequisites and prefix-cache block counts
  (section 5).
- Real corpus, all 393 roots / 1,697 subagents / 98,827 requests: every field of the raw JSON is
  reproduced exactly except `think_time` (approximate, it is not our gap), `ttft` (not in our types),
  `type` s/n on 366 root requests, and `model` unless the caller supplies the names (section 4).
  Raw -> ingest -> write -> ingest gives the identical frame except `ttft_s`.
- The format expresses our closed-loop gaps exactly and expresses spawn and join through timestamps.
  Two things are lost in a replay: the lag between a child's end and the parent call that consumes
  its result, and (in one specific case) the lag between a parent's response and a sibling child's
  start. Details and the encoding chosen: section 7.
- A finding about the corpus itself: its subagent marker carries the time of the child's first
  request, and AIPerf then starts the child the moment the parent's response returns. 1,125 of 1,697
  real subagents start after that response (median 4.7 s later, a third more than 60 s later), so a
  replay of the published corpus starts them early. `write_weka` by default writes the marker at the
  parent's response end, which keeps the delay (`marker_t="spawn"`); `marker_t="first_request"`
  writes the corpus convention.
- AIPerf's file loader does **not** read JSONL. It takes one `.json` file per trace or a directory of
  them. The one-object-per-line layout is the HuggingFace corpus layout (and our ingest's).
  `write_weka` writes either: `path` ending in `.jsonl` -> JSONL, any other path -> directory.

## 2. What AIPerf reads

Models: `dataset/loader/weka_trace_models.py`. All four classes are `extra="forbid"`: an unknown key
fails validation, so nothing of ours (kind, tool category, features) can ride along in the file.

| Object | Required | Optional (default) |
|---|---|---|
| `WekaTrace` (l.177) | `id: str`, `models: list[str]`, `block_size: int > 0`, `hash_id_scope: Literal["local"]`, `requests` | `tool_tokens` (0), `system_tokens` (0), `totals` (None) |
| `WekaNormalRequest` `type:"n"` (l.21), `WekaStreamingRequest` `type:"s"` (l.54) | `t: float`, `type`, `model: str`, `in: int`, `out: int` | `hash_ids: list[int]` ([]), `input_types` ([]), `output_types` ([]), `stop` (""), `api_time` (None), `think_time` (None); `ttft` (None) only on `"s"` |
| `WekaSubagentEntry` `type:"subagent"` (l.95) | `t`, `type`, `agent_id: str`, `subagent_type: str`, `status: str`, `requests` (n/s only: no nesting), `models: list[str]` | `duration_ms: int` (None), `total_tokens` (None), `tool_use_count` (None), `tool_tokens` (0), `system_tokens` (0) |

How the loader (`dataset/loader/weka_trace.py`) and the scheduler use them:

| Field | Use |
|---|---|
| file layout | `_probe_file` (l.1229) requires suffix `.json` and one JSON object; `_enumerate_files` (l.1278) globs `*.json` in a directory, sorted by name. CLI: `--input-file <dir> --custom-dataset-type weka_trace`. |
| `t` | seconds; must be finite and >= 0 (`_validate_weka_timestamp`, l.107). Becomes `Turn.timestamp` (ms). Top level: root time. Nested: one basis per corpus; `auto` reads the corpus as *relative to the marker* if any nested `t` is more than 1 µs before its marker, else *absolute* (`_infer_weka_timestamp_basis`, l.180). We always write absolute, never before the marker. |
| `api_time` | `Turn.api_time_ms`; None or negative counts as a zero-length interval. Enters the delay (next row), the overlap test for spawns, and the subagent end when `duration_ms` is None. |
| delay before request k | `_end_to_start_delay_ms` (l.399, used at l.2110 for the root and l.2425 for children): `max(0, t_k - t_{k-1} - api_time_{k-1})` over consecutive requests of one conversation, in list order. This is our `gap_before_s`, clipped at 0. |
| `think_time` | only with `--use-think-time-only` (l.2106): then the delay is `think_time` instead. |
| `type` s/n, `ttft` | not used for replay ("Both types are replayed identically", tutorial). |
| `in`, `hash_ids`, `block_size` | the prompt: block j of the request is the deterministic decoding of `hash_ids[j]` (`block_size` tokens), so equal ids mean equal text. `in` need not be `len(hash_ids) * block_size`: "a hashed partial last block holds the first `in % bs` tokens" and positions past the hashed part are filler (`weka_synth_buf.py`, l.206, l.386). No `hash_ids`: the whole prompt is filler, no shared prefix. |
| `out` | `max_tokens` = max(out, 1) (`_cap_output`, l.1375; children l.2454). |
| `model` | mapped per trace onto the `--model` list: the model of the first root request -> first `--model`, others in order of first appearance. The trace-level `models` list is ignored. Chain detection never continues a chain across models. |
| `hash_id_scope` | only `"local"` validates: one id namespace per trace file, shared by the root and its subagents. |
| `input_types`, `stop` | `_classify_turn_input` (l.976): `tool_result` in own `input_types` -> tool-result turn, other `input_types` -> user input; if absent, previous `stop == "tool_use"` -> tool result. Only changes message shape with `AIPERF_DATASET_WEKA_TOOL_SHAPED_MESSAGES=true`. |
| subagent position | spawned from the **last root request before the entry in list order** (l.2206). No such request: the subagent is dropped (`_dropped_subagent_indices`, l.925). |
| subagent `t` | `start_timestamp_ms` of the SPAWN branch = min over the entries of the branch (l.2253). |
| `duration_ms` | subagent end = `t + duration_ms/1000` (`_sa_end_seconds`, l.437). **Join**: the first later root request (list order) with `t + 1e-6 >= end` gets a SPAWN_JOIN prerequisite (l.2224); none -> background branch, nobody waits (l.2246). Entries with the same (spawning request, join request) form one branch. |
| `agent_id` | child conversation id `<trace>::sa:<agent_id>`; duplicates among retained subagents are an error (l.1444). |
| `total_tokens`, `tool_use_count`, `status`, `subagent_type`, subagent `models` | validated, not used for scheduling. |

Scheduler (`timing/`), the rules that produce the actual delays:

- **R1 next turn.** `agentic_replay._dispatch_next_turn` (l.1577) and `request_rate.handle_credit_return`
  (l.335): turn k+1 is issued `delay_ms` after turn k **returns**. Closed loop.
  Under fixed schedule (`fixed_schedule.handle_credit_return`, l.171) it is issued at its absolute
  `timestamp` instead (not earlier than the return). Trace datasets are promoted to fixed schedule by
  default; `--no-fixed-schedule` (with `--concurrency`) or the `agentic_replay` mode give R1.
- **R2 spawn.** `branch_orchestrator.intercept` (l.879) runs when the spawning turn returns and starts
  the branch's children; each child's first turn is issued `max(0, child turn-0 timestamp - branch
  start_timestamp_ms)` later (`_child_dispatch_offset_ms`, l.1344).
- **R3 spawn during the response.** `on_credit_issued` (l.481): if the branch start is before the
  spawning turn's recorded end (`branch_start < timestamp + api_time`, l.508, `api_time > 0`, root
  turns only), the branch starts when the turn is **issued**, offsets measured from the turn's
  recorded timestamp.
- **R4 join.** `_maybe_suspend_parent` (l.1530): when the turn before a gated turn returns, the
  parent is suspended and a timer of the gated turn's own delay is armed (`_gated_turn_delay_ms`
  l.1569, `_arm_join_replay_deadline` l.1591). It is released when both the timer has elapsed and all
  children of the branch have completed (`PendingBranchJoin.can_release`, l.227). So the gated call
  is issued at `max(previous return + delay, last child completion)`. Turns between the spawn and the
  gated turn are not held ("Delayed joins (K>1)", module docstring).
- **Chain detection.** Before any of this, the loader re-partitions requests by hash-prefix evidence
  (`weka_agent_chains.py`; tutorial section "Flattened-Agent Detection"): a request that does not
  extend the previous one's ids (side call, fork, rewritten context that is touched again) is moved
  to a sibling child conversation `::fa:` / `::aux:` / `::wg:`, with SPAWN/JOIN wiring derived the same
  way. It applies to the real corpus and to our files alike. `AIPERF_DATASET_WEKA_SPLIT_FLATTENED_AGENTS=false`
  turns it off (one conversation per root and per subagent entry).

## 3. Field mapping (`write_weka`)

Clock: every session gets the closed-loop clock of `types.to_unified`: `start_0 = 0`,
`start_k = start_{k-1} + latency_{k-1} + gap_before_s_k` (unknown latency = 0, or `default_latency_s`);
a child's clock is shifted by its `start_offset_s`.

| Output field | From `Session` / `Call` | If the `Call` lacks it |
|---|---|---|
| trace `id` | root `Session.id` | |
| trace `block_size` | root `provenance['block_size']` | 64 |
| trace `hash_id_scope` | `"local"` | ids shared across roots lose that meaning (not expressible) |
| trace `models` | sorted distinct request models of the tree | |
| `t` | clock, seconds since the root start, rounded to 1 µs; non-decreasing per session | a gap below `-latency` would make it decrease: moved to the previous start, counted in `stats['t_clamped']`, warning |
| `api_time` | `latency_s` | `default_latency_s` if given, else the key is omitted (AIPerf: zero-length interval; our reader: `latency_s=None`) |
| `think_time` | `max(0, gap_before_s)`; 0 on a child's first call; absent on the root's first call (as in the corpus) | |
| `in`, `out` | `in_tokens`, `out_tokens` | |
| `hash_ids` | `Call.hash_ids`; if all ids of the tree share the high 32 bits, the low 32 bits are written (inverse of the ingest's namespacing), else the ids as they are | `missing_hash_ids="error"` (default): `ValueError` naming the session and the options. `"simulate"`: logical chain, `ceil(in/64)` ids per call, an appended-to prompt keeps all previous ids, a rewritten one keeps `floor((in - new)/64)`. `"empty"`: `[]` (no prefix reuse in the replay). |
| `model` | not in our types. Argument `model`: a name or `f(session, call)`; else `provenance['models'][idx]`, `provenance['model']` | `"agentgen-main"` for every request. One name is the neutral choice: AIPerf maps names to `--model` and treats a model change as a different agent. `subagent_model` sets the children's name. |
| `type` | `"s"` for root requests, `"n"` for subagent requests (corpus convention) | |
| `ttft` | not in our types | not written |
| `input_types` | `["tool_result"]` for kind `tool_result`, `["text"]` for `user` / `subagent` | written only if the session has some `user` / `tool_result` call; kind `unknown` gets none |
| `stop` | `"tool_use"` if the next call is a `tool_result`, `"end_turn"` if it is a `user` call or there is none | same condition |
| subagent entry | one per child session with at least one call | |
| position in `requests` | right after the request of the call whose `spawns` lists the child | not listed anywhere, or parent is not the root (nested): after the last root call that started at or before the child (`stats['anchored_by_time']`, `['nested_flattened']`) |
| subagent `t` | `marker_t="spawn"` (default): `min(child start, end of the spawning call)`. `marker_t="first_request"`: child start (corpus) | |
| `duration_ms` | `round((end of the child's last request - marker t) * 1000)` | |
| `total_tokens` | sum of `in + out` over the child's requests | |
| `agent_id` | child id without the `<root id>/` prefix, else the whole id; duplicates raise | |
| `subagent_type`, `status`, `tool_use_count`, subagent `models` | `"Subagent"`, `"completed"`, `null`, sorted distinct models (what the corpus has) | |

Not written (no field exists and extra keys are forbidden): `Call.tool_category`, `Call.compaction`,
`Call.new_tokens`, `Session.features`, `Session.provenance`, kinds other than tool_result / text.
`read_weka` re-derives `new_tokens` (prompt growth), `compaction` (`phi.compaction_flags`) and `kind`
as `from_unified` does for the ingested corpus. Use `write_unified` to keep everything.

`read_weka(path)` accepts JSONL, one `.json`, or a directory; derivation as `ingest/weka.py`
(`gap_before_s = t_k - (t_{k-1} + api_time_{k-1})`, child id `<root>/<agent_id>`, ids namespaced
`(trace index << 32) | id`), with `Call.spawns` set on the last root request before the entry.

`write_mooncake(sessions, path, start_times=None)`: one row per call, `timestamp` (int ms),
`input_length`, `output_length`, `hash_ids`, `session_id`, sorted by time. `start_times`: one value per
root (seconds; sequence in root order, or mapping id -> seconds). **Default: every root starts at 0**
(roots overlaid): a placeholder, not an arrival process. The call time is root start + session offset
+ closed-loop clock, so recorded service times are baked into the timestamps. Parent/child links do
not exist in this format. Pass `--isl-block-size 64` to AIPerf (its default for this format is 512).

## 4. Round trip on real data

`python -m experiments.sessions.writer_validate --stage roundtrip` (12 min). For each of the 393 raw
lines of `data/raw/weka_full/traces.jsonl`: `ingest.weka.load` -> `from_unified` -> `write_weka` ->
(a) compare with the raw JSON key by key, (b) `ingest.weka.load` again and compare frames, (c)
`read_weka` and compare with the sessions. `--stage parquet` does the same for the first 12 roots
starting from `data/processed/weka_full.parquet` and checks that those parquet rows equal a fresh
ingest (they do, all columns).

Mode "exact" = `marker_t="first_request"` plus the recorded model names passed in through `model=`.
Counts: 393 traces, 56,798 root requests, 42,029 subagent requests, 1,697 subagent entries.

| Field | Result |
|---|---|
| trace `id`, `models`, `block_size`, `hash_id_scope`; order of `requests` (where each subagent entry sits) | exact, 393/393 |
| request `t`, `in`, `out`, `hash_ids`, `api_time` (root and subagent) | exact, 98,827/98,827 |
| request `model` | exact when supplied; **not reconstructable from `Session`/`Call`** (no model field; `from_unified` drops the column). Default output has `agentgen-main` everywhere. |
| subagent `t`, `agent_id`, `subagent_type`, `duration_ms`, `total_tokens`, `tool_use_count`, `status`, `models` | exact, 1,697/1,697 (`models` needs the names) |
| request `type` | subagent requests exact (all `n`); root: 56,432/56,798, the other 366 are `n` in the raw file and `s` in ours. Not in our types; AIPerf ignores it. |
| `ttft` | present on 56,432 root requests, **never written**: not in our types. `ttft_s` is the only column that differs after the second ingest. |
| `think_time`, root | approximate: within 1 µs on 55,178 of 56,405 (97.8%); the rest differ by up to 2.6e5 s (p99 of the differing ones 96 s). Weka measures it from the latest event including a subagent's completion; ours is `max(0, gap)`. |
| `think_time`, subagent requests after the first | within 1 µs on 20,827 of 40,332 (51.6%); median error of the rest 0.44 s. The raw value is 0 on about half of them although the gap is not. |
| `think_time`, first subagent request | raw is 0 on 1,249 of 1,697 and positive on 448 (median 0.7 s); we write 0. |

`think_time` cannot be reproduced because it is a different quantity from `gap_before_s` (see the
`ingest/weka.py` docstring); AIPerf uses it only under `--use-think-time-only`, where our file then
gives our gap.

Second ingest: frames identical in every column except `ttft_s` (all 98,827 rows), and with the
default settings also except `model`. `read_weka` returns sessions equal to `from_unified`'s for all
2,090 sessions (ids, parents, offsets, gaps, latencies, tokens, hash ids, kinds, compaction flags,
spawns). Counters over the corpus: `t_clamped` 0, `hash_len_mismatch` 0, `anchored_by_time` 0.

Default mode differs from the raw file, by design, in `model`/`models` and in the marker: subagent
`t` and `duration_ms` are unchanged for the 572 subagents that start inside the parent's response and
moved for the other 1,125 (median 4.74 s, p90 507 s, p99 4,344 s earlier, same end).

## 5. Validation with AIPerf itself

`pip install aiperf` into a venv in the session scratch directory worked (aiperf 0.14.0).
`aiperf validate` only knows `mooncake-trace`; there is no validate target or dry run for Weka
files, so the loader class is called directly, without any server:

    python -m experiments.sessions.writer_validate --stage export --dest <dir>      # project env
    <venv>/python experiments/sessions/writer_aiperf_check.py --dir <dir> --out r.json

`writer_aiperf_check.py` runs `WekaTraceLoader.can_load`, `load_dataset` (pydantic validation of every
file) and `convert_to_conversations` (timestamp preflight, chain detection, delays, SPAWN branches,
SPAWN_JOIN prerequisites, `validate_for_orchestrator_v1`) with AIPerf's defaults. The tokenizer and
prompt generator are stubbed exactly as in AIPerf's unit tests
(`tests/unit/dataset/loader/test_weka_trace.py`, `_stub_prompt_generator_for_reconstructor`), so the
prompt text is not checked; timing and topology do not depend on it.

Input: 30 real roots that have subagents, as (1) the original raw objects, one
`.json` each, (2) ours in exact mode, (3) ours with default markers and recorded models, (4) ours with
all defaults.

| Loaded by AIPerf | traces | conversations | turns | SPAWN branches | SPAWN_JOIN prerequisites | background branches |
|---|---|---|---|---|---|---|
| original raw objects | 30 | 1,114 | 5,652 | 110 | 100 | 10 |
| ours, exact mode | 30 | 1,114 | 5,652 | 110 | 100 | 10 |
| ours, default markers, recorded models | 30 | 1,114 | 5,652 | 110 | 100 | 10 |
| ours, all defaults (one model name) | 30 | 1,112 | 5,652 | 110 | 100 | 10 |

- All four directories pass `can_load`, pydantic validation and `validate_for_orchestrator_v1`.
- **Original vs. ours (exact mode): no difference at all** over 1,114 conversations: session ids,
  and per turn `timestamp`, `delay`, `api_time_ms`, `model`, `max_tokens`, `branch_ids`,
  `prerequisites`, `input_kind`, `reset_context`, theoretical prefix-cache hit/total blocks; per
  branch id, children, mode, background flag, `start_timestamp_ms`. Same with chain detection
  switched off (265 conversations = 30 roots + 235 subagent entries).
- Default markers: the only difference is `start_timestamp_ms` on 33 of 110 branches (the branches
  whose children all start after the parent's response), which is the intended change.
- One model name: 2 conversations fewer (1,112): two chains that AIPerf had split off because the
  model changed are now continuations. Turn count unchanged. This is the cost of not having model
  names in our types.
- `--weka-nested-timestamp-basis auto` resolves our files to the same conversations as `absolute`.

Mooncake: `aiperf validate mooncake-trace <file>` passes on the real slice ("5,652
rows are Mooncake-compatible"), on the worked example and on generated sessions;
`aiperf analyze-trace --block-size 64` reads it (theoretical hit rate 0.90 on an 8-root slice).

## 6. Worked example: does a replay issue the calls our sessions specify?

`writer_validate.example_sessions()`: one root with five calls; call 1 spawns a batch of two
subagents; the parent continues with call 2 while they run; call 3 starts after both have ended.

    root  c0 [0, 2)   c1 [3, 7)   c2 [7.5, 8.5)   c3 [30, 33)   c4 [35, 36)
    A     starts 7.4 (0.4 s after c1 returns): [7.4, 11.4) [12.4, 17.4) [17.9, 21.9)
    B     starts 8.0 (1.0 s after c1 returns): [8, 18) [20, 26)

File (default `marker_t="spawn"`): `requests = [c0, c1, <A t=7.0 duration_ms=14900>, <B t=7.0
duration_ms=19000>, c2, c3, c4]`, inner `t` = the children's own starts.

What AIPerf's loader built from it (run): root turns with delays `[None, 1000, 500, 21500, 2000]` ms
(= our gaps); one SPAWN branch on turn 1 with children `ex::sa:A`, `ex::sa:B`,
`start_timestamp_ms=7000`; SPAWN_JOIN prerequisite on turn 3 (the first root request with
`t >= 21.9` and `>= 26`); child delays `[None, 1000, 500]` and `[None, 2000]`.

Issue times by rules R1-R4 (`writer_aiperf_check.simulate`, our re-statement of the scheduler applied
to those conversations), with every request taking its recorded `api_time`:

| | c0 | c1 | A0 | c2 | B0 | A1 | A2 | B1 | c3 | c4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Session | 0 | 3 | 7.4 | 7.5 | 8.0 | 12.4 | 17.9 | 20 | 30 | 35 |
| replay, `marker_t="spawn"` | 0 | 3 | 7.4 | 7.5 | 8.0 | 12.4 | 17.9 | 20 | 30 | 35 |
| replay, `marker_t="first_request"` | 0 | 3 | 7.0 | 7.5 | 7.6 | 12.0 | 17.5 | 19.6 | 30 | 35 |

Default encoding: same calls, same order, every time equal. Corpus convention: both children 0.4 s
early (the first child starts when c1 returns; the sibling keeps its distance to the first).

Step by step for the default: c1 returns at 7 (R1: 2 + 1 = 3, + 4). The branch starts on that
return (R2): A after 7400 - 7000 = 0.4 s, B after 8000 - 7000 = 1.0 s. c2 is not gated: 7 + 0.5 =
7.5. c2 returns at 8.5; c3 is gated: timer 8.5 + 21.5 = 30, children done at 21.9 and 26; R4 gives
max(30, 26) = 30.

With a server twice as slow (every service time doubled) the same rules give
`c1 5, A0 13.4, c2 13.5, B0 14, A1 22.4, A2 32.9, B1 36, c3 48, c4 56`: all gaps after a response are
kept (A0 0.4 s after c1 returns at 13, c2 0.5 s after), the parent waits for B (ends 48) and issues
c3 **at** 48, not 4 s later: see 7.1.

Variant `example_sessions(a_start=5.0)`: A starts while c1 is streaming ([3, 7)). File: `<A t=5.0>`,
`<B t=7.0>`. The branch start 5000 is inside c1's recorded interval, so R3 applies: the branch starts
when c1 is issued, A after 5000 - 3000 = 2 s, B after 8000 - 3000 = 5 s. With recorded service times
the replay equals the Session (max difference 0). With the slow server c1 runs [5, 13): A starts at
7 (right: 2 s into the response), B at 10, **before** c1 returns: see 7.2.

## 7. What the format cannot express, and the encoding chosen

1. **Lag between a child's end and the parent call that uses its result.** There is no field for it.
   A gated call is issued at `max(previous parent return + delay, last child completion)`. When the
   children finish no later than recorded, the parent's own delay reproduces the Session exactly;
   when they finish later, the call follows the last child with zero lag (4 s lost in the example).
   Nothing to choose: the parent's delay must stay `gap_before_s` to be right in the first case.
2. **A sibling that starts after the parent's response, in a batch with one that starts during it.**
   Entries with the same spawning and join request are one branch with one start time (the
   minimum). If that minimum is inside the response, all children are scheduled from the parent's
   issue time by recorded offsets (R3): right for the early child, and for the late sibling right
   only if the response takes as long as recorded. In the corpus 198 of 720 branches are mixed (295
   late siblings). The alternative, marking every child at the response end, would start the early
   child late in every replay. Kept as it is.
3. **Delay between the parent's response and the child's first request** is expressible only through
   the marker time. Corpus convention (marker = first request) drops it; our default keeps it.
   Side effect: with `marker_t="spawn"` the entry's `t` and `duration_ms` no longer equal the
   corpus's meaning ("first request", "first start to last end"); the end `t + duration` is the same.
4. **A parent that keeps issuing calls without waiting** is expressible and needs nothing special:
   only the first root request at or after the child's end is gated (c2 in the example runs freely).
   A child that outlives the root's last call becomes a background branch. What is not expressible is
   a dependency that contradicts time order (a parent call that starts after a child ended but did
   not wait for it is still gated; harmless when the recorded order holds).
5. **Which call spawned a child** is positional. We place the entry after the call that lists it in
   `spawns`. If that call started after the child (inconsistent input) AIPerf would still spawn on
   that call's issue or return: counted in `stats['child_before_spawn_call']`.
6. **Nested subagents.** `WekaSubagentEntry.requests` holds only n/s requests. A grandchild is written
   as a subagent of the root, anchored on the last root call that started before it
   (`stats['nested_flattened']`). The corpus has depth 1 only.
7. **Overlapping calls inside one session** (negative `gap_before_s`: 2.6% of main-stream pairs).
   `t` keeps the recorded starts, AIPerf clips the delay to 0. With chain detection on, side calls
   are moved to sibling conversations and keep their offset; otherwise they run back to back.
8. **Session boundaries are AIPerf's, not ours.** Chain detection re-partitions by hash prefix: on 30
   real roots, 1,114 conversations with detection and 265 without (roots +
   subagent entries). For 20 generated sessions with simulated chains: 21 conversations (one
   rewritten context became a `::fa:` child). Gaps hold inside a detected chain.
9. **Ids shared across roots** (`hash_id_scope` must be `"local"`), `ttft`, model names, tool
   categories, compaction flags, features: no field, or not in our types (section 3).
10. **Unknown latency.** The clock then has zero-length calls; gaps are exact, but the timeline is
    compressed, subagents never count as starting "during" a response, and Mooncake timestamps lose
    the service times. `default_latency_s` fills a constant.

## 8. Generated sessions

`python -m experiments.sessions.writer_validate --stage generated`: `generate.fit` on 1,500 TraceLab
sessions, `generate_sessions(model, 20)`: 341 calls, kinds user / tool_result, latency present, **no
hash ids, no children** (as of this work item). `write_weka` with defaults raises `ValueError`
("... has calls without hash_ids ... pass missing_hash_ids='simulate' ... or 'empty'").
With `missing_hash_ids="simulate"`: 20 traces written, AIPerf loads them (20 roots, 341 turns,
0 `reset_context` turns), `read_weka` gives back ids, token counts, kinds and gaps; Mooncake file
passes `aiperf validate`; `write_unified` writes 341 rows.

First version of the simulated chain used the rule of `gen.common.iter_prefix_chains` (keep
`floor((in - new)/64)` blocks). AIPerf then flagged 317 of 341 turns `reset_context`: under its
convention the partial last block belongs to the prompt, so dropping it means the previous prompt is
not a prefix of the next. Keeping the whole previous chain when the prompt was only appended to
gives 0 resets. This also matters for whatever the prefix fill (W5) emits when `in_tokens` is not a
multiple of 64: `stats['hash_len_mismatch']` counts calls whose id count is outside
`[floor(in/64), ceil(in/64)]`, but it does not check this prefix property.

Sessions with children and hash ids are covered by the hand-built example, by tests on hand-built
trees (nested, unlisted, overlapping, missing latency) and by the real corpus.

The complete generator (side calls, fan-out, fill) was being added to `generate.py` by another agent
while this was written. One ad-hoc run of its working-tree state (not a test, not re-runnable from
the repository: `fit(df, pool_df=df)` on 30 Weka roots, 12 generated trees): 60 sessions, 48
children, 1,486 calls, all with hash ids, 137 negative gaps. `write_weka` with defaults: no warning,
all counters 0, `check_weka_record` clean; `read_weka` returns all 60 sessions (gaps, offsets,
latencies, tokens, hash ids, spawn anchors); AIPerf loads the directory: 205 conversations with chain
detection (the side calls become sibling chains), 60 without; Mooncake file passes `aiperf validate`.
Its child ids are `gen-3-0.c0`, not `<root>/x`: the writer stores such an id whole as `agent_id` and
`read_weka` returns it unchanged (an `agent_id` that starts with the root id is taken as the session id).

## 9. Verified by running / by reading

Run: all tests; the full-corpus round trip; the parquet round trip; AIPerf's pydantic models and
`WekaTraceLoader` on real, example and generated output (file acceptance, conversations, delays,
branches, prerequisites); `aiperf validate mooncake-trace`.

Read, not run: the scheduler (rules R1-R4). No request was sent, so `simulate` is our reading of
`branch_orchestrator.py` / `agentic_replay.py` / `request_rate.py` applied to conversations AIPerf
built; the issue times in section 6 rest on that reading. The prompt text and tokenizer path were
stubbed. The `aiperf profile` command line was not executed. The parallel reconstruction path
(many traces, multiprocessing) was not exercised; it is documented as byte-identical to the serial one.

Suggested command, from the tutorial and `docs/cli-options.md`, untested:

    aiperf profile --url <server> --model <served> --endpoint-type chat --streaming \
        --input-file <dir written by write_weka> --custom-dataset-type weka_trace \
        --weka-nested-timestamp-basis absolute --no-fixed-schedule --concurrency <roots in flight>

Without `--no-fixed-schedule` the run is promoted to fixed schedule (each turn at its absolute `t`,
not before the previous return); real idle gaps of hours are replayed as they are unless
`--inter-turn-delay-cap-seconds` is set (AIPerf warns: "Authored inter-turn delay exceeds 60s").

## 10. Open questions

- **Marker default.** `marker_t="spawn"` deviates from the published corpus to keep spawn delays. If
  files must be indistinguishable from the corpus, use `"first_request"` and accept that children
  start at the parent's return.
- **Spawn delays in the corpus are long** (a third over 60 s after the preceding root request's end). A
  response does not take a minute to launch a tool, so for many subagents the "preceding root
  request" is probably not the real spawner (dropped requests over the size cap, or a main stream
  that was idle). This affects the fan-out model (W4) as much as the writer; not investigated here.
- **`ingest/weka.py` assumes `api_time` is present** (`own[i-1]["api_time"]`): it raises `KeyError`
  on a file written from sessions with `latency_s=None`. `read_weka` handles it. Not changed (W4 owns
  the file).
- **Model names.** One placeholder name makes subagents and parent the same model for AIPerf's chain
  detection and model mapping. If the generator should distinguish a small subagent model, `Session`
  needs a model field (or `provenance['model']`, which the writer already reads).
- **Chain detection on generated sessions.** Whether to recommend
  `AIPERF_DATASET_WEKA_SPLIT_FLATTENED_AGENTS=false` for our output depends on what the prefix fill
  emits for side calls and compactions; to be decided once W5/W4 output goes through the writer.
- **Root arrival times** for Mooncake (and for any multi-root Weka replay, where AIPerf's own
  concurrency or trajectory logic decides) belong to the arrival half; the default of 0 is a placeholder.
