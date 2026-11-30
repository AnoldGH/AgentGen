# Enrichment experiment: replay a small pool of real sessions, or generate from it?

Status: 0 of 258 units of the `full` configuration have a result file; 258 are missing (list: `python -m experiments.sessions.enrich.units --missing`).
This file is written by `python -m experiments.sessions.enrich.report`; sections 4 and 5 are computed from the unit files that exist, the rest is fixed text in `notes_text.py`.

Missing units: b1 copilot: 109, b1 tracelab: 69, b2-cover copilot: 12, b2-down copilot: 18, b3 copilot: 20, b3 tracelab: 30.

## 1. Question and setup

Someone owns a small pool of n real agentic sessions and needs a workload of N sessions, N much
larger than n. Two options: replay the n sessions repeatedly, or fit the generator on the n
sessions and generate N new ones. Which one says more about the population the pool came from?
Everything is offline (no GPU): workloads are scored with `agentgen.sessions.phi` against a large
set of held-out real sessions.

**Populations**

| | Copilot-Azure (main) | TraceLab (second) |
|---|---|---|
| pool universe | `copilot_azure_sample` (27,324 sessions, a hash-selected 10% of the release) | the training developers of a 70/30 developer split (`evaluate.split_developers`), splits (0, 1, 2) |
| pool | n sessions drawn without replacement | ALL sessions of d developers drawn without replacement |
| truth | 40,000 sessions drawn at random from the other 90% of the full release | all sessions of the held-out developers of the split |
| fresh real sessions | N sessions from a second, disjoint set of 40,000 (REF) | none (the truth is all there is) |

**Workloads**, each of N = 5,000 sessions, built from one pool:

- `replay`: pool sessions resampled with replacement (`phi.anchor_replay`). Colour: grey, "Real traces replayed".
- `ours`: `generate.fit(pool)` then `generate_sessions`, all defaults: the skeleton generator
  (smoothed bootstrap with 20 nearest neighbours and bandwidth h = 1.5, then the call model). Blue, "AgentGen (ours)".
- `ours_h05`: the same fitted model sampled with h = 0.5. An ablation of the one dial that moves
  the generator between replay (h = 0) and its default; dotted blue.
- `naive`: every call drawn independently from the pool's calls (`phi.anchor_bad`). Red, "Request-level generator".
- `mix` (B3): every pool session once plus N - n generated sessions; `mix50`: N/2 replayed plus N/2
  generated. Green, "Real + AgentGen".
- `real`: N fresh real sessions (Copilot only). Black, "Real (held-out)": the error a workload of
  N new real sessions has against the truth, i.e. the floor set by N and by the size of the truth.

**Scores** (`common.score`; one engine and one setting for every workload)

- Distribution: every error of `phi.compare_summaries`; the tables show joint structure
  (`joint_energy`), calls and duration per session, prompt, new-token and output length per call, top-5% session share.
- Cache: hit ratio under TTL 1 / 5 / 10 / 60 min and unbounded, hit by call position, hit vs. idle
  gap, per-session footprint (closed-form engine: these traces have no hash ids). LRU is left out:
  it needs a start schedule and a slow per-request loop.
- Tails: 95th and 99th percentile over sessions of calls, duration, largest prompt and cache
  footprint (distinct resident 64-token blocks x seconds under a 5-min TTL), as estimate / truth.
- Duplicates (B2a): sessions with identical (in_tokens, out_tokens) sequences.
- Downstream (B2c): peak resident cache tokens and the 99th percentile of calls in flight when the
  N sessions start on a fixed seeded Poisson schedule (mean inter-arrival
  5 s on Copilot-Azure, 60 s on TraceLab; window: the last
  three quarters of the start period; a session keeps its latest prompt until its next call or 5 min after the call ends).
- Coverage (B2b): share of 5,000 held-out sessions with a workload session within a
  radius in standardized feature space; the radius is the one at which 1,000 fresh real
  sessions cover half of them. Precision: share of workload sessions with a held-out session within the radius.

**Grids of this configuration (full)**

- B1, Copilot-Azure, pool size in sessions (x pools): 5 (x10), 10 (x10), 25 (x10), 50 (x10), 100 (x10), 200 (x10), 500 (x10), 1000 (x10), 2000 (x8), 5000 (x6), 10000 (x4), all (x1); plus 10 draws of N fresh real sessions.
- B1, TraceLab, pool size in developers (x pools per split): 1 (x6), 2 (x6), 5 (x4), 10 (x3), 20 (x3), all (x1).
- The `all` pool is one pool; it gets 3 workload seeds instead.
- B2 cover (Copilot): pools 25 (x3), 100 (x3), 1000 (x3), 5000 (x2), workload sizes (25, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000).
- B2 down (Copilot): pools 25 (x6), 100 (x6), 1000 (x6), 5 workload seeds per pool.
- B3: Copilot 25 (x5), 100 (x5), 500 (x5), 2000 (x5); TraceLab 1 (x2), 2 (x2), 5 (x2), 10 (x2), 20 (x2) per split.

## 2. Assumptions and limits

1. **Session-level pools on Copilot-Azure are the optimistic case for both methods**: a pool is an
   i.i.d. sample of the population. A real small trace comes from a few users over a short window.
   TraceLab pools are drawn by developer for that reason; there the truth is small (16 developers),
   so its curves are noisier and have no "fresh real" line.
2. **The generator is used as shipped** (`generate.fit` defaults, skeleton only). Subagents, side
   calls and prefix hash ids (the Weka stages) are not part of this experiment: neither trace has
   parent links or hash ids, and the Weka release has 393 roots, too few for a learning curve.
   No setting is re-tuned per pool size; `ours_h05` is the only variant.
3. **The truth is finite.** Errors below the black line cannot be told apart from zero.
4. **Tails of a workload of N = 5,000**: its 99th percentile rests on 50 sessions.
5. **Duplicates are exact copies.** Generated sessions are never exact copies; whether they are
   near-copies of their donors is what the novelty ratio and the precision of B2b measure.
6. **Coverage depends on the radius**; two radii are reported. Coverage alone rewards scatter,
   which is why precision is reported next to it.
7. **The downstream numbers are simulations of ours** (interval sweeps), not a serving system, and
   the start schedule is an assumption shared by all workloads.
8. **The "all" pool has no pool-to-pool spread**; its band is over workload seeds only.
9. **Copilot-Azure timestamps** are completion times turned into starts (data/processed/STATUS.md);
   this affects every workload equally.

## 3. How to run it (cluster)

Everything is a module run from the repository root. Data directory: `$AGENTGEN_DATA` (default
`<repo>/data/processed`), needs `copilot_azure.parquet`, `copilot_azure_sample.parquet`,
`tracelab.parquet`. Results: `$AGENTGEN_ENRICH_OUT` (default `experiments/sessions/enrich/out`).

```
# 1. once, before the array job (the only step that writes the cache; under 1 min, 1.4 GB measured)
python -m experiments.sessions.enrich.prepare --source copilot
python -m experiments.sessions.enrich.prepare --source tracelab
# 2. one line per unit; run line $SLURM_ARRAY_TASK_ID of this list
python -m experiments.sessions.enrich.units > units.txt        # --count, --missing, --stage prepare|main|all
# 3. any time, on whatever units exist
python -m experiments.sessions.enrich.report
```

- A unit does one pool, writes one CSV under a temporary name and renames it, and skips itself
  when the file exists (`--force` recomputes). A killed unit leaves nothing behind but a
  `.<name>.tmp<pid>` file, which is never read.
- Units only read the cache; nothing is locked. Start them after both prepare commands returned.
- Every random draw is seeded from the unit's indices (`common.sseed`), so a rerun gives the same
  file and the pools of B1, B2 and B3 with the same indices are the same sessions.
- A pool on which the generator cannot be fitted, or a workload that cannot be generated, becomes
  `fit_failed = 1` / a `FAILED` row with the error text in `note`; the unit still exits 0.
- One process per unit, one thread (`MKL_THREADING_LAYER=SEQUENTIAL` is set by `import agentgen`;
  also export `OMP_NUM_THREADS=1`). Packages: numpy, pandas, pyarrow, scipy, matplotlib (report
  only, Agg backend) and PyYAML, which the shared `agentgen.gen.archetypes` imports.
- The cache holds pickled pandas objects: prepare and the units must run in the same environment.
- `python -m experiments.sessions.enrich.run_all [--quick] [--workers k]` does the three steps on
  one machine. `--quick` (18 units, 1 to 3 minutes, results under `out_quick/`) is the smoke test.

### Expected cost of a full-size unit (N = 5,000)

Measured with THIS code at full size on the workstation (16-thread desktop, 4 units running at
once, Windows; one unit per kind and size, so treat them as +-50%):

| unit | measured wall time | peak memory |
|---|---|---|
| prepare copilot (cuts 2 x 40,000 sessions out of the full release) | 27 s | 1.4 GB |
| prepare tracelab (3 splits) | 5 s | 0.6 GB |
| b1 copilot, n = 100 | 125 s (fit 3 s; a generated workload 35 to 75 s, a resampled one 5 s) | 0.8 GB |
| b1 copilot, n = 10,000 | 238 s (fit 37 s) | 1.6 GB |
| b1 tracelab, 5 developers (524 sessions) | 113 s | 1.0 GB |
| b1 tracelab, 20 developers (5,232 sessions) | 229 s (fit 32 s) | 1.3 GB |
| b3 copilot, n = 2,000 | 88 s | 0.9 GB |
| b2 cover, n = 1,000 (2 x 20,000 generated sessions) | 407 s | 1.4 GB |
| b2 cover --ref | 5 s | 0.6 GB |
| b2 down, n = 100 (5 seeds) | not finished inside a 9 min cap; 10 to 12 min expected from the per-workload times | under 1 GB while it ran |

The quick run (N = 300; measured table at the end of section 5 of the quick notes) takes 5 to 40 s
and 0.5 to 0.7 GB per unit: there a unit is mostly start-up, loading and the fit, so it says
little about full size beyond "every path runs".

Extrapolated, NOT measured: the two `all` pools. The fit and the novelty distances grow as n
squared (fit 37 s at 10,000 sessions, so about 4 to 5 min at 27,324), each of the 3 seeds then
costs as much as a whole n = 10,000 unit, and the nearest-neighbour blocks reach about 1 GB.

| unit | pool size | expected wall time | time request | memory request |
|---|---|---|---|---|
| prepare (either source) | - | under 1 min | 15 min | 4 GB |
| b1 copilot | 5 to 5,000 | 2 to 3 min | 30 min | 4 GB |
| b1 copilot | 10,000 | 4 min | 30 min | 4 GB |
| b1 copilot | all (27,324; 3 seeds) | 15 to 25 min (extrapolated) | 2 h | 8 GB |
| b1 copilot --ref, b2 cover --ref | - | under 1 min | 15 min | 4 GB |
| b1 tracelab | 1 to 5 developers | 1 to 2 min | 30 min | 4 GB |
| b1 tracelab | 10 / 20 developers | 3 / 4 min | 30 min | 4 GB |
| b1 tracelab | all (36 developers; 3 seeds) | 10 to 15 min (extrapolated) | 1 h | 8 GB |
| b2 cover | 25 to 5,000 | 6 to 9 min | 45 min | 4 GB |
| b2 down | 25 to 1,000 (5 seeds) | 10 to 12 min | 45 min | 4 GB |
| b3 | 25 to 2,000 sessions, 1 to 20 developers | 1 to 3 min | 30 min | 4 GB |

Simplest safe setting for the whole array: 2 h and 8 GB per task, one core. Expected total: about
15 core-hours for the 258 units. The requests leave a factor of 4 or more over the expected time
because cluster cores and file systems may be slower than the desktop these were measured on.

## 4. Verdict on the enrichment claim

_No B1 unit has run in this configuration yet: no verdict._ Section 6 holds what the interrupted workstation run suggested.

### Figures and their one-sentence takeaways

_no figure yet_

## 5. Result tables (generated)

## B1 on copilot: pools in sessions

_no B1 unit of this source yet_

## B1 on tracelab: pools in developers

_no B1 unit of this source yet_

## B2: what repetition costs (Copilot-Azure)

### B2a: distinct sessions and exact duplicates in a workload of N sessions (median over pools)

_no B2 cover unit yet_

### B2c: a downstream estimate and its spread (fixed seeded Poisson start schedule)

_needs B2 down units and B1 --ref units; not there yet_

## B3 on copilot: mixing real and generated sessions

_no B3 unit of this source yet_

## B3 on tracelab: mixing real and generated sessions

_no B3 unit of this source yet_

## Measured cost of the units that exist (wall seconds, peak resident memory)

_no data yet_

n = pool size (sessions or developers; the B1 `--ref` units appear under n = N; b2-cover `--ref` under n = 0). Peak memory is NaN where the platform gives no cheap reading.


## 6. Preliminary observations (NOT results)

Before the experiment was moved to the cluster, an earlier version of this code ran on the
workstation at full workload size (Copilot-Azure, N = 5,000, truth of 40,000 sessions) for TWO
pools at three pool sizes. Those files were deleted with the restructuring; the numbers below are
kept only to say what to look for in the cluster results. Two pools per size is not a result.

| pool n | metric | replay | ours (h = 1.5) | ours_h05 | N fresh real |
|---|---|---|---|---|---|
| 25 | joint_energy | 0.314 | 0.345 | 0.267 | ~0 |
| 200 | joint_energy | 0.096 | 0.167 | 0.107 | |
| 2,000 | joint_energy | 0.016 | 0.097 | 0.031 | |
| 25 / 200 / 2,000 | c_prompt | 0.100 / 0.044 / 0.009 | 0.465 / 0.144 / 0.115 | 0.070 / 0.022 / 0.037 | 0.007 |
| 25 / 200 / 2,000 | hit_ttl5 (abs. error) | 0.019 / 0.013 / 0.003 | 0.058 / 0.133 / 0.042 | 0.026 / 0.018 / 0.008 | 0.004 |
| 25 / 200 / 2,000 | 99th pct. of calls per session (truth 285) | 140 / 300 / 290 | 1,234 / 590 / 427 | 221 / 302 / 299 | 263 |
| 200 | 99th pct. of the largest prompt (truth 269K) | 259K | 967K | 352K | 274K |
| 25 / 200 / 2,000 | share of exact duplicates | 0.995 / 0.960 / 0.634 | 0 | 0 | 0 |

- With the default bandwidth the generator was worse than replay on almost every distribution,
  cache and tail metric at all three sizes, and it OVERESTIMATED the tails (replay underestimates
  them at n = 25: the 99th percentile of 25 sessions is their maximum).
- A few generated sessions were absurd: a largest prompt of 379 million tokens in one probe at
  n = 1,000, and a peak cache memory of 7.6e10 tokens at n = 200 against 2.0e7 for real sessions.
  The skeleton profile has no prompt ceiling (`max_prompt` is applied in the native profile only).
  Expect the downstream numbers of `ours` to be dominated by such sessions.
- h = 0.5 was close to replay on the distribution metrics and had no duplicates.
- `generate.fit` did not raise on any pool down to n = 3 sessions (and on single developers with
  34 sessions). At n = 25 every sampler donor has fewer than 20 neighbours, 4% have none, and all
  call-model residual tables for human pauses and 92% of those for tool waits are pooled over
  every stratum, i.e. the stratification is gone below a few hundred sessions.

## 7. What was not done

- No full-size run of this version of the code: only the quick configuration ran end to end.
- Weka (subagents, hash ids) is outside the experiment (section 2, item 2).
- LRU hit ratio and anything that needs a GPU or a serving system.
- B2b and B2c on TraceLab: there is no second held-out set to play the fresh real sessions.
- No re-tuning of the generator for small pools (number of neighbours, bandwidth, minimum stratum
  size); the experiment measures the generator as it is, plus one bandwidth.
