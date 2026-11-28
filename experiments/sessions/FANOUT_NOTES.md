# Subagent fan-out on Weka: findings and model (W4)

Data: `data/processed/weka_full.parquet` (full release, 393 root sessions, 1,697 subagents, 98,827
requests; see `data/processed/STATUS.md`, entry `weka_full`). Code: `agentgen/sessions/fanout.py`.
Everything below is produced by `python -m experiments.sessions.fanout_validate` (about 3 min),
which writes `out/fanout/characterization.yaml`, `fanout_model.yaml`, `validation*.csv`.

## 1. What fan-out looks like

Definitions. A *spawn event* is one parent call and the children it starts. The spawning call of a
child is the parent call in flight when the child starts, else the last parent call that ended
before it. This rule matters: 34% of children start while a parent call is still streaming (the
client runs a tool as soon as its block has arrived), at a median of 76% through that call.
Attributing children to "the last call that ended" splits real batches and gave 833 events with
18% of multi-child batches joined; the rule above gives 639 events and 63%.

| Question | Result (full release) |
|---|---|
| Sessions that spawn | 175 of 393 = 44.5% |
| By parent calls (terciles <= 40, 41-99, >= 100) | 32% / 35% / 66% spawn |
| Children per spawning session | median 4, mean 9.7, p90 21.6, p99 110, max 153 |
| Spawn events per spawning session | median 2, mean 3.7, p90 8, max 66 |
| Per call | 1.1% of all root calls are spawn events (1.6% in spawning roots; median root 2.5%); 0.030 children per root call |
| Share of all requests made by subagents | 42.5% (58.3% in the capped variant, whose main stream lost half its calls) |
| Position in the session | early-weighted: median relative position 0.34, 34% of events in the first fifth, 11% in the last fifth; first event at median position 0.11 (call 7). Beta(0.74, 1.16) fits (D = 0.025, p = 0.32) |
| Clustered or spread | spread: 17% of consecutive events are on adjacent calls; gaps look memoryless within a session (median gap / mean gap 0.77; 0.69 expected) |
| Children per event | 50% single; median 2, mean 2.7, p90 4, max 80; 81% of children belong to a batch. 11 events of more than 10 children hold 20% of all children. No named family fits |
| Start of the first child | 47% in-stream; otherwise median 0.7 s after the call ends (p75 6 s, p90 137 s) |
| Start of later children in a batch | median 4.8 s after the previous one (p90 27 s); only 3% wait for the previous sibling to end |
| Child length | calls median 16 (p90 47, max 789); duration median 136 s (p90 723 s); first prompt median 33K tokens, median prompt 50K, median output 395; Spearman(calls, duration) 0.86 |
| Child vs. parent | a child has 12% of the parent's calls (median), 0.4% of its duration, 20% of its median prompt. Child calls and duration are unrelated to the parent's calls, duration and prompt size (\|rho\| < 0.1). They do depend on the batch (median 20 calls for single children, 11 in batches of 4+) and on the session (intraclass correlation of log calls by root 0.47) |
| Children alive at once | max per spawning root: median 3, p90 6, max 10; 72.6% of spawning roots run 2+ at once; 70.6% of subagent calls are issued while a sibling is running. The maximum of 10 is also the release's own filter (peak concurrent subagents <= 10) |
| JOIN | 70% of events are joined: the parent's next call starts only after every child has ended, a median of 2.1 s later. 77% for single children, 52% for batches of 4+. It is a property of the session: 101 roots always wait, 25 never, 46 mix. When the parent does not wait it issues a median of 3 calls (p90 17) while the batch runs. Only 3.0% of parent calls in spawning roots start while a child is alive; 1.2% of children end after the parent's last call |
| Nesting | depth 1 only: no subagent entry contains a subagent |
| Model | 60% of children use the parent's main model, 20% a haiku-class model, 20% another one |

Earlier numbers from the capped variant hold: 44% spawn, median 4 (p90 22), 72% several at once.
The "43% of calls are subagent calls" figure is the full release's; the capped file gives 58%.

## 2. Model

`fit_fanout(weka_df, bucket_feature="calls", n_buckets=3) -> FanoutModel`;
`FanoutModel.sample(parent_features, parent_calls, rng) -> list[dict]`, one dict per child:
`event, spawn_call, rank, batch_size, join, join_lag_s, start_in_stream, start_frac,
start_offset_s` (relative to the END of the spawning call; negative = in-stream), `features
{calls, duration_s, first_prompt, in_tokens_med, out_tokens_med}, model_rel, depth, bucket`.
`place(call_start, call_end, specs)` puts the children on the parent's clock and delays the
parent's later calls for joined events. `to_yaml` / `from_yaml` store the whole model.

Sampling order: bucket of the parent's call count -> spawn? -> number of events -> positions ->
per event: batch size, join, first-child start, stagger -> per child: features.

| Component | n | Choice | Fit |
|---|---|---|---|
| P(spawn \| bucket) | 136 / 127 / 130 roots | Bernoulli 0.324 / 0.354 / 0.662 | Wilson intervals in the YAML |
| Events \| spawn, bucket | 44 / 45 / 86 | geometric(p = 0.67) / discretized lognormal (0.71, 0.72) / (1.15, 0.90) | D = 0.04 / 0.07 / 0.07, p = 0.44 / 0.28 / 0.10 |
| Event position | 639 | Beta(0.74, 1.16), iid per event | D = 0.025, p = 0.32 |
| Batch size | 639 | empirical table + per-root effect (ICC 0.32) | geometric, zeta, lognormal rejected (D >= 0.10) |
| First child in-stream | 639 | Bernoulli 0.47; fraction of the call (median 0.70) and delay after it: empirical | Beta, lognormal rejected |
| Stagger | 462 / 596 | empirical, separately for batches <= 4 and > 4; at most 10 alive per batch | lognormal rejected |
| Join | 172 roots, 635 events | per-root probability ~ Beta(1.65, 0.58); lag empirical | beta-binomial beats one Bernoulli by 60 log-likelihood units |
| Child calls | 1,697 | discretized lognormal (2.68, 1.00) | D = 0.039 (accepted on D; bootstrap p < 0.01) |
| Child duration | 1,697 | lognormal (5.00, 1.23) | D = 0.046 (same) |
| Child output median | 1,697 | lognormal (5.93, 0.66) | D = 0.033 (same) |
| Child first prompt, median prompt | 1,697 | empirical quantiles | lognormal rejected (D = 0.11, 0.16) |
| Dependence between child features | 1,697 | Gaussian copula on normal scores, per-root random effect (ICC 0.44-0.78), mean shift by batch-size class | not tested |

Rule for every distribution: a named family is used when its Kolmogorov distance D <= 0.05 or a
parametric bootstrap (200 replicates, refit each time) gives p >= 0.05; otherwise the empirical
distribution is stored. With n = 1,697 clustered children a p-value rejects any smooth family, so
the three child marginals are accepted on D alone; the YAML records D and p for every candidate.

**Assumptions** (also in the YAML):
- **A1, transfer.** Fan-out depends on the parent only through one shared feature, the number of
  main-stream calls, in three buckets. No other trace has parent-child links, so this cannot be
  tested. The buckets (<= 40, 41-99, >= 100 calls) come from Weka, which contains only sessions of
  20+ requests: for shorter parents the lowest bucket is an extrapolation.
- A2. Events are placed independently of each other and of the parent's gaps, tokens and tools.
- A3. Batch size, child timing and JOIN do not depend on the parent's features.
- A4. Child features depend on batch-size class and a per-root effect, not on the parent's features.
- A5. Depth is 1.

## 3. Validation

70/30 split of root sessions, 10 splits x 2 sampling seeds. The model is fitted on the train roots
and sampled for every test root (its features and real call timeline). Distances: absolute
difference for shares, Wasserstein-1 on log values for counts and lengths. `floor` is real train
vs. real test (the contract's floor). `floor_n` compares the test roots with a train subset of the
same size, which is what a perfect model could reach, since a sampled set is as small as the test
set. `bad` spawns one child per call i.i.d. and draws child features independently.

| Metric | floor (sd) | floor_n (sd) | model (sd) | bad | vs. floor | vs. floor_n |
|---|---|---|---|---|---|---|
| share of sessions that spawn | 0.055 (0.038) | 0.056 (0.039) | 0.067 (0.050) | 0.332 | good | good |
| children per session, all roots | 0.128 (0.050) | 0.146 (0.057) | 0.169 (0.074) | 0.427 | good | good |
| children per session, spawning roots | 0.205 (0.070) | 0.252 (0.099) | 0.292 (0.120) | 0.399 | between | good |
| max simultaneous children (W1, children) | 0.243 (0.064) | 0.286 (0.065) | 0.343 (0.148) | 0.887 | between | good |
| share of spawning roots with 2+ at once | 0.065 (0.040) | 0.077 (0.051) | 0.080 (0.051) | 0.354 | good | good |
| share of child calls while a sibling runs | 0.079 (0.032) | 0.090 (0.055) | 0.103 (0.087) | 0.470 | good | good |
| share of parent calls while a child runs | 0.006 (0.005) | 0.007 (0.005) | 0.007 (0.005) | 0.184 | good | good |
| subagent share of all calls | 0.090 (0.048) | 0.104 (0.062) | 0.102 (0.070) | 0.090 | good | good |
| child calls | 0.266 (0.188) | 0.317 (0.203) | 0.306 (0.237) | 0.262 | good | good |
| child duration | 0.299 (0.194) | 0.359 (0.190) | 0.361 (0.253) | 0.295 | good | good |
| child median prompt | 0.185 (0.085) | 0.228 (0.078) | 0.234 (0.089) | 0.197 | good | good |
| child first prompt | 0.125 (0.028) | 0.127 (0.038) | 0.130 (0.047) | 0.128 | good | good |
| child median output | 0.153 (0.045) | 0.175 (0.051) | 0.189 (0.077) | 0.154 | good | good |

Good = within one sd of the floor. 11 of 13 metrics are within the contract floor and all 13 within
the same-size floor; the two "between" metrics are 0.02-0.04 above the threshold and far from the
bad anchor. How to read this:
- The five child-length rows cannot distinguish the model from the bad anchor: the anchor resamples
  the training children, which is the floor by construction. They only show that the fitted
  marginals do no harm.
- The floors are wide (a few roots hold most children), so "within the floor" is a weak statement.
  Verdicts on the two borderline rows changed between runs of the script with different sampling
  streams.
- Mean statistics on the test roots, real vs. sampled: spawn share 0.454 vs. 0.439; children per
  spawning root median 3.7 vs. 4.6, p90 21.8 vs. 18.8, mean 10.2 vs. 8.5; 2+ at once 0.733 vs.
  0.724; child calls while a sibling runs 0.673 vs. 0.598; subagent share of calls 0.435 vs. 0.376.
  The model is too heavy in the middle of the children distribution and too light in the tail.
- The bucket feature does not matter on held-out Weka roots: no buckets, duration buckets and
  prompt-size buckets score the same as call-count buckets (`validation_summary.csv`). Test and
  train have the same mix of session lengths, so this test cannot show a benefit; the bucket
  matters only when the model is applied to a population with a different mix, which is A1.
- The split is over sessions, not developers (Weka has no user ids), which favours both the floor
  and the model.

## 4. What the model does not capture

- The extreme tail: sessions with 100+ children (real p99 110, sampled about 65) and their share of
  subagent calls.
- Any link between where a spawn happens and what the parent is doing there: gaps, context size,
  tools. A spawning call is followed by a long parent gap in reality (the parent waits); the model
  only reports `join` and leaves it to `place` or the generator to delay the parent. If the
  skeleton already marks agent-tool calls, pass them as `candidates` to `sample`.
- Dependence between events of one session beyond the per-root effects: order of events, sizes
  growing or shrinking over the session, bursts on adjacent calls (17% in the data, by chance only
  in the model).
- The concurrency limit across events: at most 10 children alive is enforced inside a batch, not
  across batches of one session (sampled sessions reach about 11 at the 99th percentile).
- Calls inside a child: only targets (calls, duration, token medians) are produced. Validation
  spreads a child's calls evenly over its duration, for real and sampled sessions alike (real share
  of child calls while a sibling runs: 0.706 measured, 0.687 with even spacing).
- Side requests and overlapping requests inside a session (STATUS.md), nesting deeper than 1,
  failed or cancelled subagents (every recorded subagent has status "completed"), and the choice
  of model beyond same / haiku / other.
- Anything about sessions shorter than 20 requests or with more than 10 concurrent subagents: the
  release excludes them.
