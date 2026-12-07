# AgentGen

Synthetic agentic LLM sessions (coding agents such as Claude Code) generated from real traces, for
evaluating LLM serving systems. CS 498 MLSys course project, UIUC, Fall 2026.

A generated session is a complete tree: the root session's calls (prompt, new and output tokens,
tool waits, human pauses, compaction), its subagent sessions, and 64-token prefix hash ids for every
call. Sessions carry relative timing only; start times come from a separate scheduler.

## Layout

| Path | Contents |
|---|---|
| `agentgen/schema.py` | unified per-request schema shared by all traces |
| `agentgen/ingest/` | converters from raw traces to the unified schema (`python -m agentgen.ingest <source>`) |
| `agentgen/cachesim.py` | block-level prefix-cache simulator (LRU, TTL, unbounded) |
| `agentgen/sessions/` | the session generator (below) |
| `agentgen/gen/`, `agentgen/metrics/` | earlier request-level generator and trace metrics |
| `experiments/sessions/` | evaluation harness and per-component validation scripts |
| `experiments/sessions/decision/` | cache-decision experiment (TTL and capacity chosen on generated vs. real sessions) |
| `experiments/sessions/enrich/` | small-pool experiment (generate from n real sessions vs. resample them) |
| `experiments/s1`, `s2`, `s3` | trace characterization and request-level baselines (mid-semester) |
| `cluster/` | Slurm scripts for the two experiments |
| `presentation/` | slide figures and the deck builder |
| `tests/` | unit tests |

### Session generator (`agentgen/sessions/`)

| Module | Role |
|---|---|
| `types.py` | `Session` and `Call` dataclasses; conversion to and from the unified schema |
| `phi.py` | per-session feature vector and the comparison metrics |
| `sampler.py` | smoothed bootstrap of per-session feature vectors (bandwidth `h`; `h = 0` copies the source session) |
| `calls.py` | call sequence given a feature vector |
| `fanout.py` | subagent spawning, fitted on Weka |
| `fill.py` | prefix hash ids, transplanted from similar real Weka sessions, with a growing-chain fallback |
| `target.py` | steering toward a target by reweighting source sessions |
| `writers.py` | Weka-format JSON (read by AIPerf), Mooncake JSONL, parquet |
| `generate.py` | `fit(train_df, pool_df=...)` and `generate_sessions(model, n, ...)` |

```python
import pandas as pd
from agentgen.sessions import generate, writers

train = pd.read_parquet("data/processed/weka_full.parquet")
model = generate.fit(train, pool_df=train)
sessions = generate.generate_sessions(model, n=100, seed=0)
writers.write_weka(sessions, "out/generated")
```

## Setup

Python 3.10 or later (developed on 3.11).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r cluster/requirements.txt
python -m pytest tests -q
```

Processed traces go in `data/processed/` (not stored here): `tracelab.parquet`,
`weka_full.parquet`, `copilot_azure_sample.parquet`, and for the small-pool experiment
`copilot_azure.parquet`. Set `AGENTGEN_DATA` to use another directory. Raw traces are converted
with `python -m agentgen.ingest <source>`.

## Evaluation

```bash
python -m experiments.sessions.evaluate --variant gen --source tracelab --splits 10 --seeds 2
```

scores a generator variant against held-out real sessions, next to two anchors: resampled training
sessions and a request-level generator that draws each call independently.

## Running the experiments on Slurm

Both experiments are CPU-only.

```bash
module load python/3.11          # if the cluster uses modules
bash cluster/setup_env.sh        # creates .venv
bash cluster/check_data.sh       # confirms the traces are present
export PARTITION=<partition>     # ACCOUNT=<account> if required; MAXPAR, EXTRA_SBATCH optional
bash cluster/submit.sh all       # or: decision | enrich
bash cluster/submit.sh status
```

Each stage submits an array job and a report job that runs after it. Units skip themselves when
their result file exists, so resubmitting a stage only reruns missing units. Logs go to
`cluster/logs/`.

- Jobs inherit the submitting shell's environment, so on clusters where the venv's Python comes from
  a module, load that module before `submit.sh`.
- Six small-pool TraceLab units need up to 30 GB, above the default 8 GB; rerun missing units with
  more memory (`sbatch --mem=48G ... cluster/run_units.sbatch <units file>`).
- Smoke tests: `python -m experiments.sessions.decision.run_all --quick` and
  `python -m experiments.sessions.enrich.run_all --quick`.

Reports are written by `python -m experiments.sessions.decision.report` and
`python -m experiments.sessions.enrich.report`.
