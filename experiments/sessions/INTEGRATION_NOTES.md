# Integration: one generator for complete session trees

Code: `agentgen/sessions/generate.py` (the only package file changed). Variants:
`experiments/sessions/variants_full.py`. Driver for several variants on shared fits:
`experiments/sessions/integration_eval.py`. Tests: `tests/sessions/test_generate.py` (15).
Nothing was changed in `phi.py`, `types.py`, `evaluate.py`, `sampler.py`, `calls.py`, `fanout.py`,
`fill.py`, `target.py` or `writers.py`.

Everything below was run. Numbers marked "split 0" or "in sample" are diagnostics used to choose
the design; the acceptance table (section 3) is the harness on held-out roots, 10 splits x 2 seeds.

**Result in one paragraph.** `generate_sessions` now returns complete trees: roots with
`Call.spawns`, child sessions with `parent_id` and `start_offset_s`, hash ids on every call
numbered per root, and a provenance trail for every stage. On held-out Weka roots (10 splits x 2
seeds, everything fitted on the training roots of each split) the complete generator is within
the real-vs-real floor on 38 of the 51 metrics the trace can score and at the bad anchor on none;
the raw fit it replaces had 16 and 10. Each stage earns its place on the metrics it targets:
without the fill the unbounded hit ratio is off by 4.2 points instead of 0.5 and the hit ratio of
subagent calls by 8.3 instead of 2.5; without fan-out 16 metrics fall to the bad anchor; without
side calls 5 do. The 13 metrics outside the floor are all hash-id or chain-shape metrics with a
very tight floor (hit ratio unbounded and at TTL 60 min, by position, by gap, subagent calls,
rewrite misses, lag-1 prompt correlation, block footprint, peak in-flight requests); section 3
says why for each. Getting there needed three repairs that no component's notes had asked for:
on a trace without turn labels the call model emits no gaps at all; with the TraceLab-tuned
bandwidth the sampler is too wide for 275 roots; and perturbed feature rows can ask the call
model for prompts of tens of millions of tokens. On TraceLab the fill changes nothing that
matters (section 4), and fan-out stays off there by default because TraceLab's own tool names
contradict the transfer of Weka's spawn rates.

## 1. What was built

```python
from agentgen.sessions.generate import fit, generate_sessions
model = fit(train_df)                                  # as before: sampler + calls, roots only, no ids
model = fit(weka_train, pool_df=weka_train)            # complete generator, profile "native"
model = fit(tracelab_train, pool_df=weka_df)           # complete generator, profile "transfer"
sessions = generate_sessions(model, n, seed=0,         # n roots, each followed by its children
                             side="auto", fanout="auto", fill="auto",        # stage switches
                             fanout_cond="auto", fanout_anchor=None, fanout_gaps=True,
                             fill_cfg=None, namespace_start=1, max_prompt="auto")
```

`fit(train_df)` and `generate_sessions(model, n, ...)` without the new arguments are unchanged: on
1,500 TraceLab sessions the output is identical call for call to the committed version
(sizes, gaps, latencies, kinds, tool categories, provenance), so `gen` and the other variants of
`variants_gen.py` score what they scored.

Pipeline of a tree (each stage can be switched off):

1. `sampler`: x_s of the root's MAIN chain. 2. `calls`: the main chain.
3. Side calls (`SideModel`): merged in by start time; negative `gap_before_s` marks a call that
   starts while the previous one runs (the convention of the Weka frame: 6.5% of its gaps).
4. Fan-out: `FanoutModel.sample` on the root's calls (side calls cannot spawn), then per child a
   feature vector (`ChildModel`), a main chain from a call model fitted on children, side calls,
   `place` on the root's clock; `Call.spawns`, `parent_id`, `start_offset_s` are set.
5. Fill: `fill.fill_tree` on the root and its children, one id namespace per root
   (`namespace_start + i`), so siblings share prefixes as the pool pattern says.

`provenance`: `row` (donor session), `profile`, `prompt_redraws` / `prompt_fallback`, `side`
{donor, n}, `fanout` (roots: on, bucket, cond, anchor, children, events, moved_events,
join_delay_s, and `assumption` when the model is applied to another trace; children: event,
spawn_call, rank, batch_size, join, start_in_stream, model_rel, bucket), `spec` (a child's sampled
targets), and the fill's keys `fill` (matched | simulated), `fill_reason`, `pool_id`, `distance`,
`stretch`, `fill_default_calls`, `namespace`. `Session.features` is x_s of the main chain as
sampled, with `children` / `max_live_children` set to the realised values.

| Option | Values | Default |
|---|---|---|
| `side` | True / False | native: on; transfer: off |
| `fanout` | True / False | native: on; transfer: **off** (True = assumption A1, recorded in provenance) |
| `fanout_cond` | "model", "spawn", "count", "exact" | "model"; "count" under steering (`cond` / `target`) in the native profile |
| `fanout_anchor` | None / "agent" | None |
| `fanout_gaps` | True / False | True |
| `fill` | "matched", "nearest", "random", "simulated", False | "matched" when the model has a pool |
| `max_prompt` | "auto" / True / False | native only |
| `fit(..., burst_gap_s=60, stages=("pool", "fanout", "side"), profile="auto")` | | |

## 2. Design decisions and their evidence

### 2.1 Which trace is the skeleton fitted on: both, as two profiles; Weka needs three repairs

**Can `fit` run on Weka as it is?** It runs (`gen` on `--source weka_full`, 3 splits x 2 seeds,
`out/gen@weka_full`), and it is wrong in three ways that the stages downstream cannot repair:

| metric | floor | sd | replay | bad | `gen` (raw fit on Weka) |
|---|---|---|---|---|---|
| c_prompt | 0.032 | 0.021 | 0.068 | 0.032 | 0.182 |
| lag1_prompt_within | 0.052 | 0.048 | 0.074 | 0.347 | 0.371 (worse than i.i.d.) |
| f_max_prompt | 0.059 | 0.034 | 0.065 | 0.823 | 0.253 |
| hit_unbounded | 0.001 | 0.001 | 0.003 | 0.729 | 0.364 |
| hit_vs_gap | 0.007 | 0.003 | 0.010 | 0.451 | 0.263 |
| kv_blocks_session | 0.132 | 0.042 | 0.215 | 0.352 | 1.782 |
| fan-out metrics | | | | | = bad (no children) |

1. **Roots and children are one population for it** (118 "sessions" drawn from 275 roots and
   1,385 children mixed). Repair: the native profile fits stages 1-2 on root sessions and a second
   call model on child sessions.
2. **Side calls.** A 2,944-token helper call next to a 250K-token chain is, for sizes alone, a
   compaction followed by a 250K-token append: 537 of the 905 "compactions" `phi` flags on Weka
   roots are side calls (2,661 of 3,278 on children). The call model then keeps the prompt small
   after the "compaction". Repair: `split_side` removes side calls before stages 1-2 are fitted
   (prompt under 8K tokens and under a quarter of the session's largest: `fill.call_types`) and
   stage 3 puts them back. This is option (b) of the brief applied to Weka itself.
3. **Gaps. Without turn labels the call model emits no gaps at all**: every generated gap is 0
   and the whole duration goes into latency (root latency median 80.7 s against 8.3 s real;
   split 0, in sample). Its gap model is "tool wait inside a turn, human pause between turns", and
   a session whose `turn_idx` is null has neither. Repair: `with_bursts` gives a label-less frame
   pseudo-turns before fitting, a new one wherever the gap exceeds `BURST_GAP_S`; generated calls
   keep kind "unknown". These are NOT user turns: on TraceLab, where turns are known, "gap > 60 s"
   finds turn starts with precision 0.67 and misses 37% of them (0.83 / 74% at 300 s, 0.34 / 10% at
   10 s), so no threshold recovers turns. The bursts only give the call model a short and a long
   gap regime.

   | root gaps, split 0 in sample | q25 | q50 | q75 | q90 | q95 | q99 | > 60 s | > 300 s | latency median |
   |---|---|---|---|---|---|---|---|---|---|
   | real | 2.3 | 4.8 | 9.8 | 125.6 | 236.2 | 3,325 | 0.136 | 0.044 | 8.3 |
   | no bursts | 0 | 0 | 0 | 0 | 0 | 77 | | | 80.7 |
   | one turn per session (inf) | 1.7 | 3.6 | 9.9 | 60.9 | 216.2 | 3,043 | 0.101 | 0.040 | 1.8 |
   | **60 s** | 2.0 | 4.8 | 12.3 | 130.6 | 260.6 | 3,325 | 0.146 | 0.044 | 6.1 |
   | 300 s | 1.5 | 3.8 | 9.9 | 75.6 | 251.5 | 3,131 | 0.110 | 0.046 | 4.2 |

   On the harness (split 0, 2 seeds; the complete generator before / after): hit_vs_gap 0.193 ->
   0.025-0.037, hit_ttl1 0.197 -> 0.083-0.102, hit_ttl5 0.041 -> 0.006-0.012, kv_blocks_ttl5 0.388
   -> 0.19-0.25. The three thresholds are not separable there (60 s vs 300 s over 3 splits x 2
   seeds: hit_ttl5 0.010 vs 0.020, hit_root_ttl60 0.006 vs 0.010, the rest within noise); 60 s is
   kept because it reproduces the gap quantiles and the latency best in sample.

Two further settings of the native profile, both because the defaults come from TraceLab:

- **Sampler bandwidth.** k = 20, h = 1.5 was tuned on 6,127 TraceLab sessions. On 275 Weka roots
  the neighbourhoods are too wide: sampled rows are 1.23x as far from the training rows as
  held-out roots are and the q90 of the duration is stretched 1.84x. Feature rows only, roots,
  splits 0-2, 4 seeds, W1 against held-out roots:

  | setting | calls | duration | new tokens med | first prompt | compactions | duration q90 / training | novelty ratio |
  |---|---|---|---|---|---|---|---|
  | training rows (floor) | 0.061 | 0.111 | 0.052 | 0.028 | 0.023 | 1 | |
  | h = 0 (replay) | 0.082 | 0.137 | 0.056 | 0.032 | 0.033 | 0.92 | 0 |
  | k 20, h 1.5 (default) | 0.129 | 0.260 | 0.089 | 0.060 | 0.047 | 1.84 | 1.23 |
  | k 20, h 1.0 | 0.101 | 0.194 | 0.067 | 0.043 | 0.039 | 1.30 | 0.91 |
  | k 20, h 0.5 | 0.086 | 0.155 | 0.058 | 0.034 | 0.034 | 0.95 | 0.51 |
  | **k 10, h 1.0** | 0.086 | 0.155 | 0.065 | 0.038 | 0.038 | 1.07 | 0.83 |
  | k 10, h 1.5 | 0.106 | 0.192 | 0.081 | 0.050 | 0.046 | 1.39 | 1.12 |
  | k 5, h 1.5 | 0.109 | 0.209 | 0.066 | 0.049 | 0.040 | 1.55 | 0.99 |

  `NATIVE_SAMPLER = {k: 10, h: 1.0}` is used by `fit` for the native profile (override with
  `sampler_kw`). It was chosen on these evaluation splits (features only, not the harness);
  `full_widesampler` is the ablation with the old defaults (section 3).
- **Prompt ceiling.** The call model's compaction hazard is a table over prompt / 200K with no
  data above the release's ceiling (it contains no request over 990,016 tokens). A perturbed x_s
  that asks for more growth than its compactions undo therefore runs away: over 7,371 generated
  sessions (roots and children, split 0) 2.4% exceed 990K, 62 exceed 2M and the largest prompt
  is 270M tokens (which is also 34 GB of hash ids). `max_prompt` redraws such a sequence for the
  same x_s (8 times; 9.2% of roots need it, 1.8% still exceed), then realises the donor's own
  feature row instead (`provenance["prompt_fallback"] = "donor"`: 25 of 8,283 sessions). After
  that no session exceeds the ceiling (largest 989,541). Native profile only by default; the
  skeleton path and the transfer profile are untouched so that TraceLab results do not move.

**TraceLab** keeps the skeleton fit unchanged and takes the structure stages from Weka (profile
"transfer"). Whether to inject Weka-like side calls and trims there: no by default. They are
properties of the Weka population, not of TraceLab's: side calls are 0.14% of TraceLab calls
(3.6% of sessions, nearly all a first call) against 6.2% of Weka calls (94% of roots, 33% of
children); shrinks under 1% are 0.5% against 1.8%. `side=True` injects Weka side calls into a
TraceLab skeleton (variant `full_side`); trims are not injected (the fill cannot add them and the
call model already emits TraceLab's own rewrites).

### 2.2 Side calls (stage 3)

`fit_side` stores, per real session, where its side calls sit relative to the main calls;
`overlay` transplants the pattern of ONE donor: the session's own donor row (roots: the sampler's
donor; children: the child donor), else one of the 5 sessions nearest in main-call count. Main
calls keep their clock. Two findings shaped it:

- 74% of Weka roots START with a side call (median 448 tokens), 13% of all sessions. Leading side
  calls are kept as they are.
- In subagents the "side calls" are mostly parallel helper requests that the main chain WAITS
  for: two or three 2,944-token calls start 2-3 s after a main call, run 20-85 s, and the next
  main call starts when they end. Placing each side call independently made the generated main
  chain run on underneath them (peak in-flight requests inside one child: p90 4, p99 8-9 against
  3 and 5 real). The side calls after one main call are therefore moved as a group to a nearby
  interval (3 main calls either way) long enough to hold them, and two groups do not share an
  interval. After: roots p50/p90/p99 2/3/5 (real 2/3/4), children 1/3/6 (real 1/3/5).

Generated against real (split 0, in sample): side-call share 0.049 vs 0.061 of calls, a side call
follows a side call in 39% vs 41% of cases, roots with a side call 91% vs 94%, children 35% vs 33%.

### 2.3 Children (stage 4)

- **Targets from the fan-out model, the rest from a real child.** `fanout.sample` gives (calls,
  duration, first prompt, median prompt, median output), correlated within a root (the ICC of
  0.47). `ChildModel` picks one of the 5 training children nearest to those targets (z-scored
  logs) and takes its other features (median new tokens, compactions, bursts, cacheable share);
  calls (scaled by the donor's main / all ratio), duration, first prompt and median output are
  the targets. A second `CallModel`, fitted on the main chains of children, realises it; the
  first call has kind "subagent".
- **Shared prefixes come from the fill**, not from sizes: `fill_tree` matches each child among
  pool children and transplants "this share of the first prompt is shared with a sibling". In
  generated trees 98% of later-born children share a prefix with a sibling, median 417 blocks =
  26,700 tokens = 0.91 of that prompt (pool: 87%, 465 blocks, 0.92). Almost nothing is shared
  with the parent, as in the pool.
- Generated against real children (split 0, in sample): calls median 15 vs 14, duration median
  126 s vs 128 s, first prompt 32.7K vs 33.9K, largest prompt 77K vs 73K; W1 of log prompt 0.060,
  of log gap 0.063.

### 2.4 Where spawns attach

- **Not on the "agent" tool category.** In TraceLab that category is 89% bookkeeping tools: of
  18,666 calls whose dominant category is "agent", 2,134 invoke a spawn tool (`Agent` 1,554,
  `spawn_agent` 573); the rest are `TaskUpdate` (6,701), `update_plan` (3,473), `TaskCreate`
  (2,518), `wait_agent`, `TodoWrite`, ... A `Call` carries the category, not the tool name, so the
  skeleton cannot tell them apart. `fanout_anchor="agent"` exists (it passes those calls as
  `candidates`) and is off. Weka has no labels at all: positions come from the model's Beta.
  Side calls are excluded from the candidates in both profiles.
- **In-stream starts** (34% of children) are kept as sampled: `place` starts the child inside the
  spawning call, at the same fraction of its latency.
- **JOIN.** A Weka-fitted skeleton already contains the time its parent spent waiting (the gap
  after a joined spawn IS the wait), so delaying the parent for every joined event counts it
  twice. `_fit_gaps` moves a joined event to the nearest free call, within 10% of the session's
  calls, that is followed by a gap long enough for the children's wall time; only if there is
  none is the parent delayed (`place`). It moves 62% of events and the delay added per spawning
  root falls from a median of 502 s to 0 (p90 7,120 s to 4,254 s). **It does not move any
  harness metric** (2 splits x 2 seeds, all differences under 0.003): root durations are hours,
  the waits minutes. Kept because it removes a known double count at no cost; `fanout_gaps=False`
  restores the plain rule.
- W7's finding that a third of real spawn delays exceed 60 s (so "the call before the subagent"
  may not be the spawner) concerns the attribution rule inside `fanout.extract`, which this
  integration inherits unchanged. What it writes is consistent with the writer: the child is
  listed in `spawns` of the call the fan-out model named, and `write_weka` puts the marker after
  that call (section 6).

### 2.5 Is the number of children taken from x_s or from the fan-out model: the model

On Weka roots x_s contains `children`, so the sampler already says whether a root spawns (the
zero is inherited from the donor) and roughly how much. Four rules, harness on 3 splits x 2 seeds
(fan-out metrics do not depend on the fill, which was off):

| metric | floor | sd | replay | model alone | spawn from x_s | count from x_s (best of 8) | exact count |
|---|---|---|---|---|---|---|---|
| fanout_spawn_share | 0.059 | 0.038 | 0.090 | **0.068** | 0.090 | 0.090 | 0.090 |
| fanout_children | 0.094 | 0.029 | 0.104 | 0.104 | 0.118 | **0.101** | 0.133 |
| fanout_children_root | 0.055 | 0.024 | 0.088 | **0.067** | 0.086 | 0.095 | 0.109 |
| fanout_max_live | 0.045 | 0.021 | 0.041 | **0.050** | 0.062 | 0.051 | 0.057 |
| fanout_sibling_call_share | 0.155 | 0.080 | 0.193 | 0.187 | 0.168 | 0.189 | 0.165 |

The model alone is best or tied on four of five; inheriting spawn-or-not from 275 donors is as
noisy as replay (0.090), a pooled probability per bucket is not. Forcing the exact count is
worst: the model's draws have to be padded with extra events, which dilutes the batch structure.
Differences are about one sd, so this is a weak preference. Default: "model". Under steering
(`cond` / `target`, native profile) the default becomes "count", otherwise a fan-out bucket or
target would stop at the feature row (`cond="has_fanout"` then gives roots that all spawn;
tested).

### 2.6 Fan-out on TraceLab-shaped sessions: off by default

The assumption (A1 of FANOUT_NOTES.md: fan-out depends on the parent only through its number of
calls) cannot be tested on parent-child links, but TraceLab does record which calls invoke a
spawn tool, and that contradicts a transfer of Weka's rates:

| parent calls | TraceLab sessions with a spawn-tool call | Weka roots that spawn (model's buckets) |
|---|---|---|
| under 20 | 2.5% (4,439 sessions) | not in the release |
| 20-40 | 5.2% | 32% (<= 40) |
| 41-99 | 8.6% | 35% |
| 100 and more | 26.4% | 66% |

Weka roots spawn 2.5 to 6 times as often as TraceLab sessions of the same length call a spawn
tool. So `fanout="auto"` is OFF for the transfer profile. `fanout=True` switches the Weka model on
(children are Weka-shaped: the child model is fitted on Weka children) and writes the assumption
into `provenance["fanout"]["assumption"]`. A TraceLab-calibrated spawn probability would need the
tool names in the skeleton; see open questions.

### 2.7 Which pool session a skeleton is filled from

`fill.match` draws among the 5 nearest pool sessions whatever call types they contain, and a
skeleton call whose type the partner lacks falls to the simulated rule, which on a Weka-fitted
skeleton means "shares nothing" (new tokens = the whole prompt at a shrink). Split 0, in sample,
275 generated trees: such calls were 1.1% of calls and **29% of all missed tokens** (trims
without a pattern alone 7.4%: 150 calls of about 250K tokens each, hit ratio 0 against 0.98 for
trims with a pattern). `fill="matched"` therefore chooses the partner in `generate.py`
(`_partners`, through the existing `FillConfig.partners` hook): among the 25 nearest within the
distance and stretch limits, those that leave the fewest skeleton calls without a pattern, then
one of the 5 nearest of these. `fill="nearest"` is `fill.match` as it is (ablation
`full_nearfill`). With it 0.02% of root calls and 0.3% of child calls are left without a
pattern; no session falls back to the simulated chain (roots: distance median 0.44, p99 2.2;
stretch p1-p99 0.11-4.0); 132 of the 275 pool roots serve 250 generated roots, the most used
one 12. Held-out effect: section 3.

## 3. Acceptance on held-out Weka roots

`python -m experiments.sessions.integration_eval run --variants full,full_simfill,full_randfill,full_nofanout,full_noside --splits ... ` then `merge --splits 10 --seeds 2`
(tables: `out/_integration/weka_full/table.csv`, per variant `out/<variant>@weka_full__10x2/`).
Roots split 70/30 (275 / 118, children follow), 10 splits x 2 generator seeds = 20 runs per
variant. Skeleton, side-call patterns, fan-out model, child model and fill pool are all fitted
on the TRAINING roots of each split (`fit(train, pool_df=train)`: the variant function receives
nothing else). Errors against the held-out sessions, lower is better. sd = sd of the floor over
the 10 splits; a value is "good" when it is at most floor + sd. Marks: `~` neutral (above
floor + sd, better than the bad anchor), `!!` no better than the bad anchor, `*` the i.i.d.
anchor is itself within the floor on that metric. Metrics that need labels Weka lacks (turns,
tool waits, tool shares) are n/a and left out.

| metric | floor | sd | replay | bad | **complete** | no fill (simulated chain) | fill from a random pool session | no fan-out | no side calls |
|---|---|---|---|---|---|---|---|---|---|
| f_calls | 0.115 | 0.063 | 0.130 | 0.198 | **0.115** | 0.133 | 0.110 | 0.517 !! | 0.139 |
| f_duration_s | 0.216 | 0.077 | 0.227 | 0.669 | **0.193** | 0.230 | 0.197 | 1.490 !! | 0.221 |
| f_new_tokens_med | 0.084 | 0.036 | 0.102 | 1.622 | **0.076** | 0.081 | 0.081 | 0.145 ~ | 0.078 |
| f_first_prompt | 0.133 | 0.027 | 0.134 | 0.851 | **0.117** | 0.142 | 0.129 | 1.002 !! | 0.344 ~ |
| f_out_tokens_med | 0.050 | 0.026 | 0.062 | 0.116 | **0.065** | 0.064 | 0.060 | 0.155 !! | 0.073 |
| f_compactions | 0.048 | 0.014 | 0.057 | 0.760 | **0.066** ~ | 0.059 | 0.064 ~ | 0.096 ~ | 0.169 ~ |
| f_children | 0.019 | 0.0076 | 0.020 | - | **0.017** | 0.022 | 0.019 | - | 0.020 |
| f_max_live_children | 0.014 | 0.0064 | 0.014 | - | **0.012** | 0.016 | 0.014 | - | 0.015 |
| f_cacheable_share | 0.038 | 0.019 | 0.044 | 0.603 | **0.047** | 0.083 ~ | 0.042 | 0.108 ~ | 0.049 |
| f_provider | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.0000** * | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| c_prompt | 0.052 | 0.045 | 0.082 | 0.054 | **0.081** * | 0.076 | 0.073 | 0.214 !! | 0.121 !! |
| c_new_tokens | 0.066 | 0.022 | 0.098 | 1.694 | **0.083** | 0.082 | 0.083 | 0.125 ~ | 0.123 ~ |
| c_out_tokens | 0.043 | 0.021 | 0.056 | 0.045 | **0.058** * | 0.053 | 0.060 | 0.109 !! | 0.065 !! |
| lag1_prompt | 0.018 | 0.014 | 0.021 | 0.759 | **0.028** | 0.022 | 0.021 | 0.027 | 0.217 ~ |
| lag1_prompt_within | 0.044 | 0.044 | 0.063 | 0.384 | **0.131** ~ | 0.125 ~ | 0.131 ~ | 0.280 ~ | 0.571 !! |
| compaction_share | 0.070 | 0.038 | 0.099 | 0.541 | **0.087** | 0.069 | 0.079 | 0.170 ~ | 0.182 ~ |
| compaction_drop | 0.0040 | 0.0037 | 0.0073 | 0.134 | **0.0074** | 0.0065 | 0.0085 ~ | 0.025 ~ | 0.187 !! |
| fanout_spawn_share | 0.052 | 0.039 | 0.069 | 0.424 | **0.069** | 0.061 | 0.042 | 0.424 !! | 0.066 |
| fanout_children | 0.085 | 0.030 | 0.096 | 0.756 | **0.099** | 0.119 ~ | 0.109 | 0.756 !! | 0.111 |
| fanout_max_live | 0.041 | 0.021 | 0.048 | 0.559 | **0.062** | 0.063 ~ | 0.060 | 0.559 !! | 0.062 ~ |
| joint_energy | 0.194 | 0.118 | 0.219 | 0.308 | **0.191** * | 0.221 | 0.181 | 0.769 !! | 0.237 |
| top5_share | 0.056 | 0.040 | 0.053 | 0.225 | **0.063** | 0.066 | 0.059 | 0.072 | 0.089 |
| f_max_prompt | 0.063 | 0.032 | 0.081 | 0.826 | **0.079** | 0.079 | 0.076 | 0.360 ~ | 0.078 |
| c_precompact_prompt | 0.057 | 0.037 | 0.086 | 0.584 | **0.093** | 0.081 | 0.100 ~ | 0.353 ~ | 0.191 ~ |
| lag1_resid_new | 0.028 | 0.024 | 0.054 | 0.108 | **0.033** | 0.037 | 0.034 | 0.027 | 0.022 |
| rewrite_share | 0.0035 | 0.0022 | 0.0065 | 0.136 | **0.0039** | 0.0030 | 0.0031 | 0.0057 ~ | 0.0031 |
| rewrite_miss_share | 0.0093 | 0.0067 | 0.014 | 0.119 | **0.052** ~ | 0.402 !! | 0.286 !! | 0.055 ~ | 0.055 ~ |
| zero_new_share | 0.0042 | 0.0036 | 0.0086 | 0.025 | **0.0066** | 0.0073 | 0.0079 ~ | 0.011 ~ | 0.016 ~ |
| side_call_share | 0.011 | 0.0079 | 0.015 | 0.012 | **0.017** * | 0.012 | 0.015 | 0.042 !! | 0.058 !! |
| fanout_children_root | 0.061 | 0.022 | 0.077 | 0.320 | **0.069** | 0.077 | 0.061 | 0.320 !! | 0.079 |
| fanout_sibling_call_share | 0.097 | 0.076 | 0.118 | 0.667 | **0.092** | 0.109 | 0.094 | 0.667 !! | 0.096 |
| fanout_parent_busy_share | 0.0056 | 0.0047 | 0.0072 | 0.021 | **0.0091** | 0.0096 | 0.0066 | 0.021 !! | 0.0064 |
| fanout_inflight_peak | 0.025 | 0.012 | 0.033 | - | **0.050** ~ | 0.054 ~ | 0.043 ~ | - | 0.131 ~ |
| hit_unbounded | 0.0022 | 0.0019 | 0.0031 | 0.733 | **0.0054** ~ | 0.042 ~ | 0.012 ~ | 0.0061 ~ | 0.0044 ~ |
| hit_lru | 0.188 | 0.051 | 0.046 | 0.567 | **0.082** | 0.053 | 0.077 | 0.116 | 0.083 |
| hit_ttl1 | 0.031 | 0.023 | 0.037 | 0.615 | **0.036** | 0.040 | 0.035 | 0.041 | 0.037 |
| hit_ttl5 | 0.0089 | 0.0039 | 0.010 | 0.698 | **0.012** | 0.031 ~ | 0.011 | 0.013 | 0.012 |
| hit_ttl10 | 0.0068 | 0.0032 | 0.0079 | 0.709 | **0.0094** | 0.033 ~ | 0.0094 | 0.010 ~ | 0.0092 |
| hit_ttl60 | 0.0032 | 0.0019 | 0.0037 | 0.727 | **0.0067** ~ | 0.042 ~ | 0.013 ~ | 0.0044 | 0.0059 ~ |
| hit_by_pos | 0.015 | 0.0037 | 0.020 | 0.549 | **0.024** ~ | 0.056 ~ | 0.027 ~ | 0.057 ~ | 0.041 ~ |
| hit_vs_gap | 0.0071 | 0.0021 | 0.0079 | 0.452 | **0.017** ~ | 0.050 ~ | 0.024 ~ | 0.019 ~ | 0.019 ~ |
| kv_ttl5 | 0.126 | 0.068 | 0.155 | 0.695 | **0.175** | 0.194 ~ | 0.166 | 0.976 !! | 0.138 |
| kv_session | 0.267 | 0.107 | 0.299 | 1.096 | **0.251** | 0.289 | 0.247 | 1.763 !! | 0.269 |
| hit_root_unbounded | 0.0018 | 0.0018 | 0.0022 | 0.737 | **0.0064** ~ | 0.046 ~ | 0.014 ~ | 0.0027 | 0.0051 ~ |
| hit_root_ttl1 | 0.031 | 0.024 | 0.037 | 0.618 | **0.036** | 0.040 | 0.035 | 0.042 | 0.037 |
| hit_root_ttl5 | 0.0092 | 0.0039 | 0.011 | 0.701 | **0.011** | 0.034 ~ | 0.011 | 0.012 | 0.012 |
| hit_root_ttl10 | 0.0071 | 0.0029 | 0.0080 | 0.712 | **0.0092** | 0.037 ~ | 0.0100 | 0.0091 | 0.0091 |
| hit_root_ttl60 | 0.0028 | 0.0021 | 0.0033 | 0.731 | **0.0078** ~ | 0.046 ~ | 0.015 ~ | 0.0031 | 0.0067 ~ |
| hit_root_children | 0.013 | 0.0092 | 0.018 | - | **0.025** ~ | 0.083 ~ | 0.022 | - | 0.025 ~ |
| kv_blocks_ttl5 | 0.080 | 0.021 | 0.100 | 0.367 | **0.106** ~ | 0.147 ~ | 0.107 ~ | 0.115 ~ | 0.111 ~ |
| kv_blocks_session | 0.158 | 0.053 | 0.191 | 0.328 | **0.233** ~ | 0.436 !! | 0.267 ~ | 0.220 ~ | 0.234 ~ |

Verdicts over the 51 scored metrics: **complete 38 good, 13 neutral, 0 bad**; no fill 31 / 18 / 2;
random partner 36 / 14 / 1; no fan-out 13 / 18 / 16 (+4 n/a); no side calls 27 / 19 / 5. For
comparison, `gen` (the raw fit of section 2.1, 3 x 2) has 16 good and 10 bad.

**Acceptance: the stages do what they are for.**

- **Fill** (against the simulated chain on the same skeletons): hit_unbounded 0.042 -> 0.005,
  hit_ttl5 0.031 -> 0.012, hit_ttl60 0.042 -> 0.007, hit_by_pos 0.056 -> 0.024, hit_vs_gap 0.050
  -> 0.017, root scope unbounded 0.046 -> 0.006, subagent calls in root scope 0.083 -> 0.025,
  per-session cacheable share 0.083 -> 0.047, block footprint (session) 0.436 -> 0.233, share of
  misses that fall on rewrites 0.402 -> 0.052. Each of these differences is 5 to 20 floor sds.
  The choice of partner matters less than the mechanism but is not noise: a random pool session
  gives hit_unbounded 0.012 (near one: 0.005; sd 0.002), root scope 0.014 vs 0.006, rewrite
  misses 0.286 vs 0.052; it is equal on everything that does not read hash ids.
- **Fan-out**: without it every fan-out metric is at the bad anchor by construction, and so are
  the session-level distributions, because 80% of the held-out sessions are children (f_calls
  0.517 vs 0.115, f_duration_s 1.49 vs 0.19, c_prompt 0.214 vs 0.081, kv_session 1.76 vs 0.25).
  With it: spawn share 0.069 (floor 0.052 +- 0.039), children per spawning root 0.099 (0.085 +-
  0.030), children per root 0.069 (0.061 +- 0.022), simultaneous children 0.062 (0.041 +- 0.021),
  share of child calls issued while a sibling runs 0.092 (0.097 +- 0.076), share of parent calls
  while a child runs 0.009 (0.006 +- 0.005): all six within the floor, as are f_children and
  f_max_live_children. Peak in-flight requests per root is not (0.050 against 0.025 +- 0.012).
- **Side calls**: without them side_call_share 0.058 (complete: 0.017, floor 0.011 +- 0.008),
  lag1_prompt 0.217 vs 0.028, lag1_prompt_within 0.571 vs 0.131, compaction_drop 0.187 vs 0.007,
  f_compactions 0.169 vs 0.066, f_first_prompt 0.344 vs 0.117 (74% of roots start with a side
  call), peak in-flight 0.131 vs 0.050.

Three further ablations on splits 0-2 x 2 seeds (the complete generator on the same 6 runs in
the first column; sd over 10 splits; their directories are named `...@weka_full__10x2` like the
others but hold 6 runs):

| metric | sd | complete | `fill.match` as it is (`full_nearfill`) | spawns not moved to gaps (`full_nogaps`) | sampler k 20, h 1.5 (`full_widesampler`) |
|---|---|---|---|---|---|
| hit_unbounded | 0.002 | 0.0037 | 0.0076 | 0.0037 | 0.0073 |
| hit_root_unbounded | 0.002 | 0.0057 | 0.0095 | 0.0056 | 0.0090 |
| rewrite_miss_share | 0.007 | 0.082 | 0.170 | 0.082 | 0.070 |
| f_duration_s | 0.077 | 0.190 | 0.261 | 0.191 | 0.247 |
| joint_energy | 0.118 | 0.170 | 0.215 | 0.170 | 0.244 |
| kv_blocks_ttl5 | 0.021 | 0.098 | 0.099 | 0.099 | 0.153 |
| kv_blocks_session | 0.053 | 0.238 | 0.247 | 0.238 | 0.342 |
| fanout_spawn_share | 0.039 | 0.069 | 0.064 | 0.069 | 0.095 |
| fanout_children | 0.030 | 0.138 | 0.118 | 0.138 | 0.104 |
| fanout_max_live | 0.021 | 0.088 | 0.071 | 0.088 | 0.063 |
| novelty ratio | | 0.94 | 0.95 | 0.94 | 0.92 |

- Choosing a partner that has the skeleton's call types halves the remaining hit-ratio error
  (2 sds). (`full_nearfill` consumes the random stream differently, so its other columns differ
  by sampling noise only.)
- Moving joined spawns into gaps changes nothing measurable (section 2.4).
- The narrower sampler is better by 2 sds on both block footprints and by about 1 sd on the
  hit ratios and the duration; the wide one is nominally better on two fan-out rows (under 1.5
  sd, 6 runs). The six-run fan-out numbers in this table are noisier than the 20-run ones above.

**What is within the floor and what is not (complete generator, 20 runs).**

Within: all session-level feature distributions except the compaction count (calls, duration,
median new tokens, first prompt, median output, cacheable share, largest prompt, children,
simultaneous children); the per-call marginals of prompt, new tokens and output; lag-1 prompt
correlation; compaction share and drop; joint energy and top-5% share; rewrite, zero-new and
side-call shares; six fan-out metrics; hit ratios under TTL 1 / 5 / 10 min in session and root
scope, LRU; KV footprint from sizes. Novelty ratio 0.96 (1 = as far from the training rows as
held-out sessions are), no duplicates.

Not within (all "neutral": far from the bad anchor, above floor + sd):

| metric | value | floor + sd | why |
|---|---|---|---|
| hit_unbounded, hit_ttl60 and their root-scope versions | 0.005-0.008 | 0.004-0.005 | The floor is 0.2-0.3 points: the population hit ratio of Weka barely varies between splits. The generator is too pessimistic: in sample (split 0, 3 seeds) 0.971-0.975 against 0.979 real, root scope 0.974-0.977 against 0.984. The transplant alone is 0.3-0.4 points low on real skeletons (FILL_NOTES.md section 4, same verdict); generated skeletons add about as much. |
| hit_root_children | 0.025 | 0.022 | Subagent calls hit 0.93-0.94 against 0.965 real (in sample). Their shrinking prompts keep too little: dips and drops hit 0.26-0.29 against 0.67, growing calls 0.947 against 0.966, and a child returns to its full context after a one-off prompt five times less often than a real one (127 against 650 such calls, hit 0.52 against 0.93). |
| rewrite_miss_share | 0.052 | 0.016 | 6.4% of the real missed tokens fall on shrinking prompts, 11-12% of the generated ones (in sample). Root dips hit 0.50 against 0.63, root drops 0.45 against 0.68. The real chain often drops to a one-off prompt and comes back to the full context (hit 0.98); the call model's shrinks are compactions and trims, and what follows a drop grows from the small prompt. |
| hit_by_pos, hit_vs_gap | 0.024, 0.017 | 0.019, 0.009 | By position (TTL 5 min, in sample): the second call of a session hits 0.68 against 0.58, calls 3 to 6 hit 2-4 points too little. By idle gap: calls that start within 1 s of the previous one hit 0.93 against 0.89 (in the trace these are more often forked or helper requests than in the generator), calls after 2-10 min 0.77 against 0.81; the other bins are within 1.2 points. |
| lag1_prompt_within | 0.131 | 0.088 | Generated chains are smoother than real ones (in sample 0.61 against 0.57 on roots, 0.27 against 0.15 on children, 0.47 against 0.37 pooled): the one-off prompts and resumes above are what breaks the real chain. |
| f_compactions | 0.066 | 0.062 | Borderline. After side calls are removed the "compactions" that remain include drops to one-off prompts; the count is realised by the call model as real compactions. |
| fanout_inflight_peak | 0.050 | 0.037 | Peak in-flight requests per root, p50 / p75 / p90 / p99 in sample: 2 / 4 / 7 / 15 against 2 / 3 / 6 / 16. Side-call groups explained part (fixed, section 2.2); what is left is in spawning roots: children of different events overlap (the fan-out model limits concurrency inside a batch only) and every child brings its own helper requests. |
| kv_blocks_ttl5, kv_blocks_session | 0.106, 0.233 | 0.101, 0.211 | Distinct resident blocks x time per root tree; inherits the errors in root duration (upper tail), in the number of children per root, and in orphaned blocks after drops. Borderline with the narrower sampler; 0.34 with the wide one. |

The floor itself is noisy with 118 held-out roots: one or two roots hold most children of a
split (430 to 749 held-out sessions for the same 118 roots), which is why 10 splits were used.

## 4. TraceLab

Profile "transfer": skeleton fitted on the training developers exactly as `gen` does, pool
(and, when asked, fan-out and child model) from the whole Weka release. Protocol of the harness:
3 developer splits x 2 seeds; `gen` is the committed baseline (`out/gen`, 45 good, 3 neutral).
Outputs: `out/full/`, `out/full_fanout_nofill/`, `out/_integration/tracelab/` (`part_s.csv`: the
`full_simfill` control on split 2).

| | good | neutral | bad | changes against `gen` beyond one floor sd |
|---|---|---|---|---|
| `gen` (skeleton, logical chains) | 45 | 3 | 0 | |
| `full` = `gen` + fill (hash ids on every call) | 43 | 4 | 1* | hit_lru, in one run that is a different sample (controls below); nothing better |
| `full_fanout_nofill` = `gen` + Weka fan-out | 28 | 17 | 3 | 18 worse, 3 better |

**Fill: no degradation.** Of the 48 scored metrics 42 are within 0.2 floor sd
of `gen` and 46 within 0.5 (the other two: rewrite_miss_share +0.52 sd, hit_lru +1.47 sd). The
feature-level metrics are identical to four decimals (the feature rows are sampled first and
the fill never changes sizes or gaps); the call-level ones differ because the fill's draws move
the random stream of the sessions generated after it.
Hit ratios with the transplanted ids against `gen`'s logical chains: unbounded 0.0085 vs 0.0079,
TTL 5 min 0.030 vs 0.027, TTL 60 min 0.0089 vs 0.0084, by position 0.0166 vs 0.0167, by gap
0.0208 vs 0.0212, block footprints 0.117 / 0.213 vs 0.115 / 0.214. This is what FILL_NOTES.md
section 5 predicted: TraceLab sessions contain almost none of the deviations the patterns carry.
The two verdict changes:

- `c_prompt` 0.0757 vs 0.0710 with a threshold of 0.0750: sizes are not touched by the fill, this
  is the random stream (per run it is lower in 3 of 6 runs).
- `hit_lru` 0.093 vs 0.036 (threshold 0.087): one run. Per run 0.033 / 0.002 / 0.003 / 0.051 /
  **0.419** / 0.052 against 0.054 / 0.013 / 0.004 / 0.017 / 0.043 / 0.082 for `gen`; the median is
  0.042 vs 0.030. That run is a different SAMPLE, not a different fill: the fill's draws move
  the random stream of later sessions (its c_prompt is 0.109 against 0.064 for `gen`'s run).
  Two controls on split 2, seed 0: (a) the simulated chain written as hash ids and scored with
  the same engine (`full_simfill`) reproduces `gen` to four decimals on every metric, so the
  engine is not the cause; (b) the very sessions `gen` scores, filled both ways with a separate
  random stream: hit_lru 0.0422 matched vs 0.0423 simulated, unbounded 0.0206 vs 0.0203, TTL 5
  0.0263 vs 0.0262, TTL 60 0.0181 vs 0.0179, by position 0.0250 vs 0.0255, by gap 0.0224 vs
  0.0219, block footprints 0.1825 / 0.2566 vs 0.1816 / 0.2553. On identical skeletons the
  transplant changes no cache metric by more than 0.0005 (and brings rewrite_miss_share from
  0.067 to 0.006).

Of 1,000 TraceLab-shaped sessions 994 are filled by transplant and 6 by the simulated chain (3
beyond the stretch limit, 3 beyond the distance limit); those 6 are the giants and hold 24% of
the calls. Median distance 0.78 (Weka-shaped: 0.44), median stretch 0.55: TraceLab sessions are
further from the pool and shorter than their partners, as FILL_NOTES.md found.

**Fan-out switched on (assumption A1): the harness cannot judge it, and what it shows is a
different population.** TraceLab has no child sessions, so every generated child is an error by
construction. With the Weka model 40% of TraceLab-shaped roots spawn (71% of them fall in the
lowest bucket, <= 40 calls, which Weka covers only from 20 calls up) and 1,000 roots bring 2,660
children. 18 metrics worsen by more than one sd (session-level distributions, compaction share,
pre-compaction prompt, block footprints), 3 improve by accident; the novelty ratio goes from
0.89 to 2.19 ("implausible": the children are Weka sessions). It was scored without hash ids
(`full_fanout_nofill`, closed-form engine): with the fill on, the ids of Weka-shaped children
for 2,000 roots did not fit next to the scoring in 32 GB. So: fill on TraceLab is safe; fan-out
on TraceLab is an explicit option whose output is not TraceLab-like and is not validated.

## 5. Runtime and memory

Measured on one core while another evaluation was running (so an upper bound), model fitted on
275 Weka roots (native profile), 250 roots generated and scaled to 1,000:

| stages | per 1,000 roots | output |
|---|---|---|
| everything on | **34 s** | about 3,500 children, 209,000 calls, 700M block ids |
| no fill | 30 s | |
| no fill, no fan-out (skeleton + side calls + prompt ceiling) | 10 s | |
| skeleton only | 6 s | 1,000 sessions |

Most of the time is the children (features, call sequence and side calls of 3.5 children per
root). Fitting takes 70-75 s on 275 roots with their 1,385 children (pool 15 s, fan-out model
with its bootstraps, three call models).

Transfer profile (skeleton on 6,127 TraceLab sessions, pool = all of Weka): fit 65 s; 1,000
sessions with fill 19 s (147,000 calls, 539M block ids), with fan-out and no fill 14 s (2,660
children).

**Memory, not time, is the limit.** Weka-shaped prompts are 250K tokens = 4,000 block ids per
call, so 1,000 trees hold about 5.6 GB of int64 ids. Generate in batches and write each batch
out; `namespace_start` keeps the id namespaces of successive batches apart.

## 6. Writer round trip

`write_weka` -> `read_weka` on 60 generated trees (native profile, everything on; 178 children,
16,495 calls): no warning counter is raised (`t_clamped` 0, `anchored_by_time` 0,
`child_before_spawn_call` 0, `hash_len_mismatch` 0), `check_weka_record` finds nothing, and the
tree comes back whole: same session ids and parents, every child listed in `spawns` of the same
call (178 of 178), identical prompt and output sizes in all 238 sessions, child start offsets
equal, call starts within 1e-6 s (the writer's rounding), and `phi` on the re-read sessions gives
the same hit ratios (session and root scope), sibling and parent overlap and side-call share to
six decimals. The negative gaps of side calls survive (the writer only clamps a call that would
start before the previous one starts, which the overlay never produces). Test:
`test_tree_survives_the_weka_writer`.

## 7. What remains weak

- **The 13 metrics outside the floor** (table in section 3). They share two causes: the call
  model has no "one-off prompt, then back to the full context" (it shows in rewrite misses, in
  the lag-1 correlation, in the hit ratio of subagent calls), and the hit ratios of Weka have a
  floor of 0.2 points, below the bias of the transplant itself.
- **The native profile rests on 275 training roots** (393 in all). Sampler settings (k 10, h 1.0)
  and the burst threshold (60 s) were chosen on evaluation splits 0-2, on feature rows and
  in-sample gaps rather than on the harness; they are recommendations, not pre-registered
  choices. The type definitions of the fill were also tuned on scored data (FILL_NOTES.md).
- **Bursts are not turns.** The native profile emits kind "unknown" and no turn index. Its gaps
  come from a two-regime model whose regimes are defined by a threshold, not by who was waiting.
  Nothing on Weka can test tool waits against human pauses (those metrics are n/a there).
- **The prompt ceiling is a repair outside the call model.** Without it 2.4% of generated
  sessions exceed the release's largest prompt and a few reach tens of millions of tokens. The
  cause (a hazard table with no data above 990K, and perturbed feature rows whose growth their
  compactions cannot undo) is in `calls.py` / `sampler.py`; the skeleton path (`fit(train_df)`
  alone) and the transfer profile do not have the repair unless `max_prompt=True` is passed.
- **Fan-out is the fan-out model's**: too heavy in the middle and too light in the tail of the
  children distribution (its own notes), no concurrency limit across events, child length
  independent of the parent. A child that lasts longer than the rest of its parent delays the
  parent (p90 of the added delay: 4,254 s per spawning root).
- **Child features are half transplanted**: calls, duration, first prompt and median output come
  from the fan-out model, everything else from one of the 5 nearest real children. The median
  prompt the fan-out model samples is used for matching only, not realised.
- **Side calls are replayed, not modelled**: sizes, latencies and positions of one real session's
  side calls, thinned or repeated to the generated length. Their content cannot be novel (most
  are one of a handful of fixed prompt sizes anyway), and a generated session never has more
  kinds of side-call pattern than its donor.
- **Transfer profile**: fan-out and side calls on TraceLab skeletons are Weka's, attached by
  call count alone; the fan-out part contradicts what TraceLab's own tool names say (section
  2.6). Use it as a stress option, not as a description of TraceLab.
- **One random stream for all stages.** Switching the fill, the side calls or the fan-out
  changes the draws of every later session, so two option settings with the same seed are two
  samples, not a paired comparison (this cost a control experiment on TraceLab, section 4). The
  ablations of section 3 are therefore unpaired; with 20 runs each that is enough for the
  differences reported. Giving stages 3-5 their own stream per root would make the skeleton
  independent of the options; it was not done because it would have invalidated the runs above.
- `Session.features` describes the main chain as sampled; after side calls, joins and children
  are added, `phi.session_features` of the emitted session differs (calls, first prompt,
  duration).

## 8. Open questions

- `calls.py`: should the compaction hazard be forced to 1 at the trace's largest prompt (a hard
  context limit)? That would replace the redraw-and-fallback of `max_prompt` and also protect
  the skeleton path. And should it get a "one-off prompt and resume" event? That is the largest
  single source of the remaining cache error on Weka.
- `calls.py`: a label-less trace gets no gaps. Should the burst rule live there (a documented
  fallback when `turn_idx` is null) rather than in `generate.with_bursts`?
- `sampler.py`: the bandwidth should be selected per trace (its own held-out likelihood exists);
  the native profile currently hard-codes k 10, h 1.0 from a small feature-level sweep.
- `fanout.py`: a concurrency limit across events, and child duration bounded by what is left of
  the parent, would address the in-flight peak. W7's finding (a third of real spawn delays over
  60 s) questions the attribution "the call in flight, else the last call that ended": the
  spawner may be an earlier call or a request the release dropped. The model's positions and
  in-stream share inherit that rule.
- TraceLab-calibrated fan-out: its tool names identify spawn calls (2,160 calls; 2.5% to 26% of
  sessions by length). A spawn probability per bucket fitted on TraceLab, with Weka supplying
  only what happens after a spawn (batch size, timing, child length), would replace assumption
  A1 by a much weaker one. It needs the tool name (or a "spawn" category) on `Call`; the "agent"
  category is 89% todo/plan tools.
- Is a subagent's system prompt shared across roots? Still unknown (ids are per root);
  `FillConfig.shared_child_prefix_tokens` stays 0.
- Should `Session.features` be recomputed from the emitted session? It costs a `phi` pass per
  batch; the arrival half may want the realised duration and call count.
- `evaluate.py` fits one variant per process; on Weka that refits the same model for every
  ablation. `integration_eval.py` works around it; folding a multi-variant mode into `evaluate.py`
  would be cleaner.
