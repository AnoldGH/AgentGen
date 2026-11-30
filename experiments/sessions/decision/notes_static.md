## Question

So far the generator was judged by resemblance (Level 1/2 metrics). These experiments ask whether
synthetic sessions lead to the same SERVING DECISIONS as real ones, in the project's prefix-cache
simulator, without a GPU. Code: `experiments/sessions/decision/` (`core.py` engines and decisions,
`exp_a.py`, `exp_c.py`, `validate.py`, `run_all.py`, `report.py`). Nothing under `agentgen/` or in
the existing experiment scripts was changed.

## Setup and assumptions

**Workloads** (per split, same number of ROOT sessions = held-out roots of the split):
`truth` held-out real sessions; `replay` training sessions resampled with replacement
(`phi.anchor_replay`); `ours` the generator fitted on the training sessions (`fit(train)` = the
`gen` variant on TraceLab and Copilot-Azure; `fit(train, pool_df=train)`, native profile with side
calls, fan-out and prefix fill, on Weka); `naive` independent per-request draws (`phi.anchor_bad`).
Splits are those of `experiments/sessions/evaluate.py`: 70/30, TraceLab by developer,
Copilot-Azure (10% sample) by session, Weka by root.

**Start schedule.** Session start times are another team's part. All workloads of a unit get the
same seeded Poisson schedule of root-session starts (rates in 'Configuration' below); children
keep their offset on the root's clock. Only LRU results depend on the schedule: without
cross-session prefix sharing a TTL or unbounded cache gives the same hits for any schedule.

**Simulator.** `core.sweep` reproduces `agentgen.cachesim.simulate` (prefix semantics, 64-token
blocks, refresh at request end, request-granular LRU, global scope) but computes every TTL and
every capacity in one pass. Frames with hash ids on every row (Weka truth, replay, ours) are
simulated at block level with ids unique per root, so children hit the parent's blocks. Frames
without ids (TraceLab, Copilot-Azure, and the request-level generator everywhere) use the logical
chain rule, exactly as `cachesim` `synth="logical"` / `phi` `engine="closed"`. `validate.py`
compares both engines with `cachesim` on real samples.

**Quantities.** Hit ratio is token-weighted. Misses = prefill tokens recomputed. Memory of a TTL
cache = token-seconds held per prefill token (each block stays min(time to its next refresh, TTL)
after every request end that holds it; the time a request itself runs is not counted). Memory of
an LRU cache = peak resident tokens.

**Decisions and regret.**
- (a) shortest TTL on the grid whose hit ratio is within 2 (also 5) points of the workload's OWN
  unbounded hit ratio; '>1h' if none. Regret = shortfall: points by which the real workload
  misses its own target at the TTL chosen from the other workload. Choosing too long a TTL has no
  shortfall; it shows as memory relative to the real choice.
- (b) TTL on the grid minimising `miss share + price x token-seconds held per prefill token`.
  Prices span 2.5 orders of magnitude; 1/price is the holding time at which keeping a token costs
  as much as recomputing it (10,000 s down to 33 s). Unbounded is excluded: its memory grows
  without limit. Regret = real workload's cost at the chosen TTL over its minimum cost, minus 1.
- (c) smallest LRU capacity on the grid within 2 (also 5) points of the workload's own unbounded
  hit ratio, per arrival rate. Regret = shortfall as in (a); over-provisioning shows as |log2| of
  the capacity ratio.

**Experiment C.** Steering = `generate_sessions(target=..., calibrate="sessions")` (`"rows"` for
the Weka fan-out share). It reweights which training sessions are donors; correlated properties
move with the target, and gaps inside a session are not rescaled. The 'real, gaps edited' rows
are the mechanical alternative that real traces do allow (multiply every tool wait or human
pause of the held-out sessions). Human pause was added to the requested list because the TTL
grid starts at 30 s and TraceLab's median tool wait is about 0.15 s. The sanity check compares
steered and unsteered workloads with real held-out developer groups (see `exp_c.py`).

**Known limits of the design.**
- Token-weighted ratios are dominated by a few very long sessions (TraceLab: up to 21,351 calls),
  so split-to-split spread is large; that spread is what the ± columns show.
- The request-level generator on Weka has geometric session lengths around the mean calls per
  SESSION (children included), so it has fewer calls per root than the other workloads.
- One generator seed per split in Experiment A; two per scenario in the TraceLab what-if.
- Weka has 393 roots: 118 held-out trees per unit, and steering there has few donors (targets
  can be refused with `ess_collapse`; refusals are listed, not hidden).
- No latency, no GPU, no arrival process, no cross-session prefix sharing.

## Running it

```
python -m experiments.sessions.decision.run_all --list-units > units.txt   # 46 command lines
#   Slurm array task k:  $(sed -n "${SLURM_ARRAY_TASK_ID}p" units.txt)
python -m experiments.sessions.decision.report                             # any subset of units
python -m experiments.sessions.decision.run_all --quick                    # local end-to-end test
```

Units (independent; skip themselves if the result exists; write `.<name>.tmp<pid>` then rename;
`--force` recomputes). Results: `out/exp_a/<source>/split_<i>.parquet`,
`out/exp_c/<part>/split_<i>.parquet` (quick mode: under `out/quick/`).

| unit | command | units |
|---|---|---|
| A, TraceLab | `exp_a --source tracelab --split i` | 10 |
| A, Copilot-Azure | `exp_a --source copilot_azure_sample --split i` | 10 |
| A, Weka | `exp_a --source weka_full --split i [--max-roots N]` | 10 |
| C, what-if TraceLab | `exp_c --part whatif_tracelab --split i` | 3 |
| C, sanity TraceLab | `exp_c --part sanity_tracelab --split i` | 10 |
| C, what-if Weka fan-out | `exp_c --part whatif_weka --split i [--max-roots N]` | 3 |

Environment variables: `AGENTGEN_DATA` (directory with `tracelab.parquet`,
`copilot_azure_sample.parquet`, `weka_full.parquet`; default `data/processed` under the repository
root), `AGENTGEN_DECISION_OUT` (unit files; default `experiments/sessions/decision/out`),
`AGENTGEN_NUMBA=0` (force the numpy kernels). Packages: numpy, pandas, pyarrow, scipy,
matplotlib (Agg). numba is optional and only speeds the kernels up; results are identical.
Run from the repository root (`python -m ...`).

**Expected cost of a FULL unit (estimates, not measurements).** Full-size units were not run with
the final code. The figures combine (i) the quick run on the development machine (Windows, one
core, numpy kernels; see the 'Units' table of `out/quick/DECISION_NOTES.md`) scaled by the number
of calls, and (ii) full-size runs of an earlier version of `exp_a` with the compiled kernels on
the same machine (TraceLab 24 s, Copilot-Azure 55 s, Weka 166 s per split). The numpy kernels are
several times slower than the compiled ones on the LRU pass.

| unit | wall time, estimate | suggested `--time` | peak memory, estimate | suggested `--mem` |
|---|---|---|---|---|
| A, TraceLab | 2-4 min | 30 min | 2-3 GB | 8 G |
| A, Copilot-Azure | 4-8 min | 30 min | 3-4 GB | 8 G |
| A, Weka (393 roots) | 5-10 min | 45 min | 10-14 GB | 24 G |
| C, what-if TraceLab | 10-15 min | 60 min | 3-4 GB | 8 G |
| C, sanity TraceLab | 5-8 min | 30 min | 3 GB | 8 G |
| C, what-if Weka | 5-8 min | 45 min | 10-14 GB | 24 G |

Weka memory: reading `weka_full.parquet` with its hash ids alone peaks near 7 GB (measured in the
quick run, which reads the whole file before subsampling). A full unit then holds the training
frame, one workload at a time (118 trees, about 0.7 GB of ids each) and the flattened copy of its
ids. `--max-roots N` subsamples the trace to N roots before splitting (seeded, the same subsample
in every unit); the default is all 393 roots. It lowers the per-workload part, not the 7 GB read.
One CPU per unit; nothing is multi-threaded.
