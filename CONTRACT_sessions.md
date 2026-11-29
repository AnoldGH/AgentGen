# Contract for the session generator (`agentgen/sessions/`)

Read with `PLAN_sessions.md` (what and why) and `CONTRACT.md` (unified per-request schema, cache simulator API, environment gotchas, which still apply). Root: `F:\Git Projects\AgentGen`.

## Environment
- Anaconda `python` 3.11. Set `MKL_THREADING_LAYER=SEQUENTIAL` before numpy is imported (`import agentgen` does it). sklearn and BLAS-heavy calls have crashed here before: prefer plain numpy, test early.
- Source files in this repo are a mix of LF and CRLF. Edit with the Edit/Write tools, not sed/perl string matching.
- Do not commit; the orchestrator commits after each work item passes.

## Package layout and ownership
| File | Work item | Contents |
|---|---|---|
| `agentgen/sessions/types.py` | W0/W1 | `Session`, `Call` dataclasses; `to_unified(sessions) -> DataFrame`; `from_unified(df) -> list[Session]` |
| `agentgen/sessions/phi.py` | W1 | per-session feature vector `x_s`; Level 1 and Level 2 metrics; anchors; decision rule |
| `agentgen/sessions/sampler.py` | W2 | smoothed bootstrap of `x_s`; bandwidth selection; novelty check |
| `agentgen/sessions/calls.py` | W3 | call-sequence models conditioned on `x_s`; compaction hazard |
| `agentgen/sessions/fanout.py` | W4 | subagent spawn model fitted on Weka |
| `agentgen/sessions/fill.py` | W5 | trajectory pool, matching, stretch/truncate, simulated fallback |
| `agentgen/sessions/target.py` | W6 | reweighting of the row population to a target Φ |
| `agentgen/sessions/generate.py` | orchestrator | `fit(train_df, pool_df) -> Model`; `generate_sessions(model, n, cond=None, seed=0)` |
| `agentgen/sessions/writers.py` | W7 | unified parquet, Mooncake JSONL, Weka-format JSON |
| `experiments/sessions/` | W1 owner, then each item adds a script | `evaluate.py` (splits, anchors, table), per-item scripts, `out/` |
| `tests/sessions/` | every item | unit tests on small synthetic data |
| `agentgen/ingest/weka.py`, `data/` | W4 (data part) | full Weka release as `data/processed/weka_full.parquet` |

Existing `agentgen/gen/` and `experiments/s1..s3` are frozen references: read and reuse code from them, do not edit them. `agentgen/cachesim.py` and `agentgen/schema.py` are shared; request changes through the orchestrator.

## Types
```python
@dataclass
class Call:
    idx: int
    kind: str                 # "user" | "tool_result" | "subagent" | "unknown"
    gap_before_s: float       # end of previous call in this session -> start of this one (closed-loop)
    latency_s: float | None   # recorded/sampled service time; a replay harness may ignore it
    in_tokens: int            # full prompt length
    new_tokens: int           # tokens appended since the previous call of this session
    out_tokens: int
    hash_ids: list[int] | None  # 64-token blocks; numbered per ROOT session (a root and its children share one namespace); shared across roots only on request
    tool_category: str | None
    spawns: list[str]         # ids of child sessions started by this call's response
    compaction: bool = False  # this call follows a compaction

@dataclass
class Session:
    id: str
    parent_id: str | None
    start_offset_s: float     # relative to the root session start; 0 for roots
    features: dict[str, float]  # x_s, as computed by phi.session_features
    calls: list[Call]
    provenance: dict          # e.g. {"row": train session id, "h": bandwidth, "fill": "matched"|"simulated", "pool_id": ..., "stretch": ...}
```
Sessions carry relative timing only. Absolute start times are assigned by the arrival/scheduling half. `to_unified` must produce a DataFrame that passes `agentgen.schema.validate`, with `t_abs` null and `t_rel` filled.

## Feature vector `x_s` (canonical names, order fixed in `phi.FEATURES`)
`turns, calls, duration_s, new_tokens_med, first_prompt, out_tokens_med, tool_wait_med_s, human_pause_med_s, tool_share_<category>..., compactions, children, max_live_children, cacheable_share, provider`
Features a source cannot provide are NaN, never imputed silently; each consumer states how it treats NaN.

## Evaluation protocol (W1 implements; everyone uses)
- Split by developer (`client_id`) 70/30, 3 splits x 2 seeds; fixed seeds listed in `experiments/sessions/evaluate.py`.
- Anchors on every metric: `floor` (train users vs. test users), `replay` (resampled training sessions), `bad` (i.i.d. per-request: each call's sizes and gaps drawn independently from the pooled training calls).
- Decision rule: good = within one split/seed sd of the floor; bad = no better than the bad anchor; a change improves only if its target metric drops by more than one sd and no other metric worsens by more than one sd.
- One command per variant: `python -m experiments.sessions.evaluate --variant <name>` writes `experiments/sessions/out/<name>/metrics.csv` (one row per split x seed x metric) and prints the summary table with anchors and verdicts.
- Cache metrics use `agentgen.cachesim` with identical settings for real and synthetic.

## Reporting back
Each agent's final report: what was built, the acceptance-test numbers with anchors, anything that failed or was weakened, and open questions. State what was verified by running and what was not.
