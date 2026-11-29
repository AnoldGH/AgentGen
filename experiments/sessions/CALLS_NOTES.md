# W3: call-sequence generator (`agentgen/sessions/calls.py`)

Written 2026-11-28. Everything below was run; numbers come from `out/w3_*/summary.csv`
(harness, 3 developer splits x 2 seeds) and `out/calls/validate.json`
(`python -m experiments.sessions.calls_validate`, fit on all of TraceLab).

> Superseded in part by the follow-up at the end (rewrites, residual strata, duration matching,
> the realization of the median). The acceptance table below is the first version's; current
> TraceLab numbers are in the follow-up's before/after table.

## API

```python
from agentgen.sessions.calls import fit_calls
model = fit_calls(train_df, design="pooled", ar=True)   # unified frame with turn information
calls = model.generate(x_s, rng)                        # list[Call]; hash_ids None, spawns []
calls = model.generate(x_s, rng, compaction="hazard")   # ignore x_s["compactions"], hazard runs free
model.to_yaml("agentgen/sessions/calls_model.yaml")     # every choice, parameter, n, goodness of fit
```

`x_s` is a dict or a row of `phi.session_features`. `model.generate_arrays` returns the same as
numpy arrays plus an `info` dict (rejection tries, tempering exponents, imputed medians).
The YAML is a record, not a serialization: it holds summary quantiles and the full hazard table,
not the 209-level residual tables, so a model is rebuilt by refitting (5 s on TraceLab).

## Acceptance (variant `w3_calls`, generator fed the EXACT feature rows of resampled training sessions)

Errors against held-out developers; lower is better; sd = sd of the floor over splits.

| metric | floor | replay | bad | sd | **w3_calls** | verdict |
|---|---|---|---|---|---|---|
| c_prompt | 0.056 | 0.060 | 0.056 | 0.019 | **0.071** | good* (target <= replay + sd = 0.079: met) |
| c_new_tokens | 0.110 | 0.111 | 1.926 | 0.060 | 0.106 | good |
| c_out_tokens | 0.100 | 0.093 | 0.099 | 0.033 | 0.108 | good* |
| c_tool_wait | 0.068 | 0.085 | 0.173 | 0.036 | 0.096 | good |
| c_human_pause | 0.250 | 0.283 | 1.527 | 0.141 | 0.318 | good |
| lag1_prompt | 0.031 | 0.030 | 0.961 | 0.023 | 0.026 | good |
| lag1_prompt_within | 0.071 | 0.067 | 0.919 | 0.038 | 0.052 | good |
| compaction_share | 0.020 | 0.021 | 0.870 | 0.012 | 0.020 | good |
| compaction_drop | 0.040 | 0.042 | 0.109 | 0.034 | 0.041 | good |
| hit_unbounded | 0.009 | 0.009 | 0.695 | 0.007 | 0.009 | good |
| hit_lru | 0.048 | 0.055 | 0.692 | 0.039 | 0.039 | good |
| hit_ttl1 | 0.048 | 0.056 | 0.570 | 0.026 | 0.057 | good |
| hit_ttl5 | 0.012 | 0.016 | 0.649 | 0.007 | 0.012 | good |
| hit_ttl10 | 0.009 | 0.011 | 0.671 | 0.007 | 0.008 | good |
| hit_ttl60 | 0.008 | 0.008 | 0.688 | 0.009 | 0.007 | good |
| hit_by_pos | 0.015 | 0.016 | 0.665 | 0.004 | 0.017 | good |
| hit_vs_gap | 0.015 | 0.022 | 0.430 | 0.006 | 0.019 | good |
| kv_ttl5 | 0.125 | 0.133 | 0.877 | 0.057 | 0.129 | good |
| kv_session | 0.209 | 0.209 | 1.331 | 0.048 | 0.226 | good |

All 38 scored metrics are good (33 good, 5 good*); the session-level `f_*` rows equal replay
because the features are realized (next section). `novelty_*` says "memorizing": expected, the
variant is fed training rows on purpose. `*` = the i.i.d. anchor is itself within the floor on this
metric (pooled marginals), so it cannot separate a session model from i.i.d. sampling.

- **Prompt length**: 0.071 against replay 0.060; inside replay + 1 sd (0.079) but 0.011 worse than
  replay, i.e. the generator still costs about half an sd. Per split/seed it ranges 0.02-0.11
  (replay 0.03-0.10).
- **Compaction share**: with the requested count realized the share is the real one by
  construction (9.8% on TraceLab). The honest test of the hazard is the free-running variant, below.
- **Cache metrics**: every hit-ratio metric, hit by position and hit vs. idle gap are good.

## Realization of x_s (fit on all 8,058 TraceLab sessions, one generated session per row)

| feature | result |
|---|---|
| turns, calls, first_prompt | exact in 100% |
| compactions | exact in 99.74% (21 sessions off: the growth cannot reach the requested count) |
| out_tokens_med | exact in 100% |
| new_tokens_med | within 1 token in 99%; relative error > 1% in 0.8% of sessions (sessions where rewrites/compactions are a large part of the calls) |
| tool_wait_med_s, human_pause_med_s | float noise in 99%; max error 0.005 s (a below-median gap clipped at 0) |
| tool shares | exact in 100% (the number of tool-invoking calls is set to a multiple of the shares' denominator) |
| duration_s | relative error > 1% in 0.12% of sessions |
| cacheable_share | NOT controlled: median abs. error 0.006, q99 0.12 (it is an outcome of the path) |

Stated tolerance: `calls.TOLERANCE`; tested in `tests/sessions/test_calls.py::test_realizes_features`.
How: residuals are renormalized so the order statistics that define each median equal the request;
tool waits and human pauses above their medians are tempered by one exponent so that the gaps and
latencies add up to `duration_s` (duration = sum of gaps + sum of latencies exactly in TraceLab).
A request with turns > calls is clipped to turns = calls; NaN medians that are needed are drawn from
the training population; `turns` NaN gives kind `unknown` on every call.

## Model choices and evidence (TraceLab, n in the YAML)

| component | choice | evidence |
|---|---|---|
| turn lengths | 1 + Dirichlet-multinomial(calls - turns), alpha 0.56-0.79 by turns bucket, first turn weighted x1.7-3.7 | within-session CV of turn length 0.7-1.2; first turn is 1.2-2.7x the average. KS real vs generated turn lengths 0.040 (q50/90/99: 2/18/90 vs 2/19/85). Not modelled: serial correlation of turn lengths (lag-1 0.51 on log length, mostly between sessions) |
| tools | non-final calls of a turn invoke tools (97.4% do; 4.9% of final calls do); sticky urn, stick 0.22 | repeat probability 0.728 observed vs 0.650 if shuffled |
| new tokens | (median+1) x residual; residual table by provider x median level x trigger x (tool category x position in turn | turn number): 405 strata, 119 lognormal (KS <= 0.05), 286 empirical, 165 thin strata pooled into a parent | median residual falls with position in the turn (+0.38 at steps 2-3, -0.12 at 20+), differs by tool (read +0.33, agent -0.76), and the upper tail narrows as the session median grows (q99 of the log residual 3.6 at median < 500 tokens, 1.4 above 5,000); OpenAI tails are heavier (mean residual 2.7-3.2 vs 1.9-2.5) |
| output tokens | residual by last call of the turn or not (lognormal KS 0.044 / empirical 0.083) | final answers are wider than intermediate calls |
| tool wait | residual by tool category x level of the session median (30 strata, all empirical, lognormal KS 0.08-0.37) | median wait: read 0.03 s, edit 0.08 s, exec 2.4 s, other 2.1 s, agent 0.09 s with a 600 s q99 |
| human pause | residual by level of the session median (3 strata, empirical, KS 0.11-0.15) | 26% of pauses exceed 5 min; separate from tool waits |
| latency | by provider x output bucket; Anthropic lognormal for 400-3000 output tokens, else empirical | corr(log latency, log out) 0.34; 20% of OpenAI rounds have latency 0 in the trace, so it is kept empirical. No feature pins it: it is rescaled only when the gaps cannot absorb `duration_s` |
| first prompt | taken from x_s (fallback table: empirical, lognormal KS 0.17) | |
| rewrites | prompt shrinks that are not compactions: P = 0.197 per OpenAI turn start, 0.006 Anthropic; ratio and kept prefix empirical | 1.2% of calls but 16% of all cache-miss tokens; without them hit_unbounded is biased |
| compaction trigger | life-table hazard over utilization u = prompt / W_ref (200K Anthropic, 272K OpenAI), 2% bins, per provider and per "session already exceeded 1.05 W_ref" | OpenAI: 88% of triggers at u 0.74-0.90 (hazard 0.47 at 0.86, 0.85 at 0.88). Anthropic standard: 43% at 0.74-0.90 (the 200K window) and 40% above 1.1 (1M-context sessions; second mode at u = 2.06) |
| post-compaction | prompt = ratio x previous, ratio empirical (Beta rejected, KS 0.07-0.14), median 0.15-0.18; kept prefix share empirical | median drop 85% in TraceLab; corr(log post, log pre) 0.16; corr(ratio, keep) 0.03 so the two are drawn independently |

Conditioning on the requested number of compactions: (1) rejection sampling: fresh increments and
fresh triggers until the hazard yields exactly that number (exact conditional law of the model;
89% of sessions accept at the first draw, 97% within 20); (2) otherwise the tail of the increments
is tempered (exponent in [0, 1.5]); (3) otherwise the session's window is scaled (13 of 6,127
sessions).

## Within-session dependence: what to keep

Lag-1 correlation of log residuals (value / session median) over consecutive calls inside a turn:

| | new tokens | tool wait | output |
|---|---|---|---|
| real | 0.366 | 0.352 | 0.196 |
| pooled, independent draws | 0.054 | 0.078 | -0.002 |
| pooled + AR(1) copula (kept) | 0.331 | 0.302 | 0.184 |
| kNN (5 nearest sessions, i.i.d. resampling) | 0.033 | 0.100 | 0.022 |

So consecutive sizes and waits ARE autocorrelated beyond what the session medians, the tool
category and the position explain (the 0.05-0.08 of the independent design is what those explain).
The copula coefficients are the lag-1 correlations of within-stratum normal scores (0.32 new,
0.31 wait, 0.19 output).

Harness comparison of the designs (same protocol):

| metric | sd | pooled+AR | pooled iid | kNN | pooled+AR, no duration match |
|---|---|---|---|---|---|
| c_prompt | 0.019 | 0.071 | 0.070 | 0.071 | 0.071 |
| c_new_tokens | 0.060 | 0.106 | 0.106 | 0.106 | 0.106 |
| c_out_tokens | 0.033 | 0.108 | 0.109 | 0.100 | 0.108 |
| c_tool_wait | 0.036 | 0.096 | 0.096 | 0.092 | 0.085 |
| c_human_pause | 0.141 | 0.318 | 0.319 | 0.300 | 0.288 |
| lag1_prompt_within | 0.038 | 0.052 | 0.051 | 0.050 | 0.052 |
| hit_ttl5 | 0.007 | 0.012 | 0.012 | 0.014 | 0.014 |
| hit_by_pos | 0.004 | 0.017 | 0.018 | 0.019 (neutral) | 0.015 |
| hit_vs_gap | 0.006 | 0.019 | 0.018 | 0.019 | 0.019 |
| f_duration_s | 0.064 | 0.151 | 0.151 | 0.151 | 0.161 |

No difference exceeds one sd: **the harness cannot tell the designs apart**. The metric list has no
statistic that sees residual autocorrelation (lag1_prompt is dominated by the cumulative prompt).
Kept: **pooled + AR(1)**, because it is the only design that reproduces the measured dependence,
it needs no training rows at generation time (kNN stores every training residual and, without
leave-one-out, replays the row's own calls), and it is all-good on the harness (kNN is neutral on
hit_by_pos by 0.0004). kNN is slightly better on the output and pause marginals (< 1 sd).
Duration matching costs 0.01 on c_tool_wait and 0.03 on c_human_pause (< 1 sd) and buys an exact
duration; it stays on, `match_duration=False` switches it off.

## Compaction hazard: calibration and the Copilot-Azure check

Free-running hazard (`compaction="hazard"`: the requested count is ignored):

| population | real share of sessions | generated | real median drop | generated |
|---|---|---|---|---|
| TraceLab, all rows, in sample (pooled+AR) | 9.8% | 10.4% | 0.848 | 0.846 |
| TraceLab, held-out harness (`w3_pooled_hazard`) | compaction_share error 0.0215 (floor 0.020, sd 0.012: good), compaction_drop error 0.040 (good) | | | |
| Copilot-Azure, 4,000 sampled sessions, model NOT refitted | 9.2% (8.7% on the full 10% sample; published 7.8%) | 8.2% (kNN 9.5%) | 0.787 (published 0.73) | 0.842 |

The old prototype fired in 17% of sessions; the hazard gives 10.4% against 9.8% real, at the top of
the 7-10% range, and all metrics of the free-running variant are good on the harness. Remaining gaps:

- By length and provider the free hazard is uneven: Anthropic sessions of 100-300 calls compact in
  39% of cases against 25% real; OpenAI sessions of 100-300 calls in 66% against 75%; OpenAI
  sessions over 300 calls have 12-17 compactions against 17-18.5 real. Pre-compaction prompt
  q10/50/90: 191K/241K/370K against 187K/229K/247K real: too many Anthropic extended-window
  events. The 99th percentile of the largest prompt per session is 546K (free) / 782K
  (count realized) against 463K real.
- **Copilot-Azure**: the share of compacting sessions transfers (8.2% vs 9.2%), the trigger does
  not. Copilot compacts at a median prompt of 131K (q10 63K) and drops 79%; the TraceLab hazard
  triggers at 228K and drops 84%. Copilot rows have no provider, so the pooled hazard (both
  providers in units of 200K) is applied; Copilot clients compact earlier in the window. The
  agreement of the shares is therefore partly a coincidence of two differences (Copilot prompts
  grow less per call, and trigger earlier).
- The published clustering of triggers at 50/66/80/100% of the window could not be verified: the
  release anonymizes models and gives no window. With the window guessed as the smallest nominal
  size above the 99.9th percentile of a model's prompts, 46% of Copilot triggers fall below
  u = 0.4, which says the guess is wrong (models with an optional long context), not that the
  paper is. In TraceLab the trigger sits at 83-84% of the window for both providers; nothing
  clusters at 50% or 66%.

## What failed or was changed on the way

1. Scaling the session's window to the nearest value that yields the requested compaction count
   (first version) put c_prompt at 0.092 in sample (0.037 after): sessions with no compaction grew
   to the cap, sessions with compactions ended just below their next trigger. Replaced by rejection
   sampling; window scaling is now the last resort.
2. One residual table for all sessions made the free hazard fire in 12.5% of sessions (10.6% real
   on that split), 3x too often for sessions of 10-30 calls: the multiplicative residual is not
   scale free. Stratifying by the session median and by provider fixed short sessions; the
   mid-length Anthropic bucket is still too high (above).
3. Tempering the gaps around the median itself moved the median when the count was even (22% of
   sessions off); it now pivots on the upper order statistic.
4. Tool shares from `calls - turns` slots were wrong in 17% of sessions (the real number of
   tool-invoking calls differs); the slot count is now a multiple of the shares' denominator.
5. kNN was expected to win by carrying session-specific tails; it does not on any metric by more
   than an sd, and it loses the serial dependence.

## Open questions / requests

- The harness has no metric for within-session residual dependence or for the pre-compaction
  prompt size. Suggested additions to `phi` (not edited here): lag-1 correlation of
  log(new / session median) inside turns; W1 of the pre-compaction prompt; W1 of the per-session
  maximum prompt.
- `cacheable_share` is in x_s but is not realized (median error 0.006, q99 0.12). It could steer
  the growth tail, at the cost of another search loop.
- x_s has no context-window or model feature; the provider stands in for it. A `max_prompt`
  feature would let the generator place 1M-context sessions correctly.
- Sessions whose first call is not a user message (2.5%) and user messages that arrive mid-turn
  (73 calls) are generated as ordinary turns; `unknown` rounds (3.4%) are treated as tool results.
- The fan-out model (W4) and hash chains (W5) attach to these calls; `Call.tool_category == "agent"`
  marks the calls whose response invoked an agent tool.

---

# Follow-up (out of population): Copilot-Azure, new-token distance 0.32

Harness on `copilot_azure_sample` (split by session, floor 5-20x tighter than TraceLab):
`python -m experiments.sessions.evaluate --variant w3_calls --source copilot_azure_sample`.
Floor-free diagnostic used to choose the design (training side of split 0 only; generated vs. real
for the SAME 4,000 sessions; no held-out data): `python -m experiments.sessions.calls_strata_check
<source>` -> `out/calls/strata_<source>_{before,after}.json`. The harness tables of the first
version are kept in `out/calls/before_{tracelab,copilot}.csv`.

## Cause

Not the missing labels: Copilot-Azure rows have kinds, turns and tool names, and the unknown
provider falls to pooled tables fitted on the same trace. The cause is one assumption of the first
version: **a call whose prompt shrinks without being a compaction (a "rewrite") was assumed to bring
more new tokens than the session median.**

| | TraceLab | Copilot-Azure |
|---|---|---|
| rewrites, share of non-first calls | 1.2% | 25.4% |
| prompt after / before, median | 0.986 | 0.990 |
| share of the prompt kept as prefix, median | 0.80 | 0.996 (42% keep all of it: 0 new tokens) |
| new tokens of a rewrite, median | 19,293 | 195 |
| share of all cache-miss tokens | 13% | 47% |

On TraceLab a rewrite is a Codex turn start that re-sends a fifth of the context; on Copilot-Azure
it is a 1% trim that re-uses everything. The first version (a) scaled the appends to the order
statistic that is the median "once the events sit above it" and (b) when the realized median was
off, lifted low events to just above the median. With a quarter of the calls being rewrites near
zero, (a) squeezed the appends (q75 of the log residual 0.23 vs 0.70 real) and (b) erased the mass
at zero (calls with 0 new tokens: 10.5% real, 0.3% generated). By kind of call, W1 of log new tokens
was 0.22 for appends and 1.37 for rewrites; the session median was realized in only 89% of sessions.

## Was it hidden on TraceLab?

The rewrite assumption itself holds on TraceLab (1.2% of calls, and they do sit above the median):
within deciles of the session median TraceLab was already at 0.015-0.040 in nine deciles before the
fix. Two weaknesses of the same family were present and invisible behind its floor:

- compactions were lifted above the median as well: W1 of their new tokens 0.44 (now 0.14);
- the top decile of the session median (> 5.7K tokens) was 0.09 and is 0.13: 80% of its calls come
  from about a dozen sessions of one developer (480 calls, 76 compactions each), where the
  requested compaction count is only reached by raising the tail of the increments.

## Changes (each chosen on training sessions)

1. Rewrites are ordinary members of the new-token distribution. (ratio, kept share) pairs are
   resampled jointly, given the provider and the level of the session's `cacheable_share` (rewrites
   keeping under half of the prompt: 80% when cacheable_share < 0.5, 4% above 0.95); new tokens =
   prompt - kept prefix. Tried and dropped: a residual table for the rewrite's new tokens relative
   to the session median. It fixed c_new_tokens (0.0195) but doubled the hit_unbounded error
   (0.018), because a rewrite's miss scales with the prompt, not with the median.
2. The median is realized by counting how many rewrites and compactions fall below it and scaling
   the appends to the matching order statistic (rewrites: from a first pass of the path;
   compactions: from the typical trigger, before the path is drawn), then up to 6 corrective
   passes. The "lift low events" step is gone. Counting the compactions only after the path
   inflated pre-compaction prompts on TraceLab (OpenAI median 276K against 229K real; 246K now).
3. Rewrite rate by provider x session length x turn start (Copilot: 17% of calls below 20 calls,
   29% above 100; TraceLab OpenAI: 20% of turn starts, 0.3% inside turns).
4. Residual strata: two more levels of the session median (5-10K, 10-20K, > 20K); thin strata pool
   over providers and triggers before they pool over median levels. Output-token residuals by level
   of the session's output median (q05 of the log residual widens from -1.1 to -2.9 on Copilot,
   -0.9 to -2.0 on TraceLab).
5. Duration matching tempers the human pauses first, then rescales latency, then the tool waits.
   One exponent for both (first version) doubled the tool waits above 5 min (Copilot 0.84% vs
   0.47% real, TraceLab 1.24% vs 0.64%); now 0.39% and 0.76%. In sample c_tool_wait went
   0.019 -> 0.008 on Copilot and 0.029 -> 0.010 on TraceLab.

## Before / after

Floor-free check (training sessions of split 0, generated vs. real for the same 4,000 sessions):

| | Copilot before | Copilot after | TraceLab before | TraceLab after |
|---|---|---|---|---|
| W1 log new tokens, pooled | 0.311 | 0.020 | 0.022 | 0.026 |
| W1 log prompt, pooled | 0.119 | 0.039 | 0.042 | 0.041 |
| calls with 0 new tokens, real / generated | 10.5% / 0.3% | 10.5% / 10.8% | 0.05% / 0.03% | 0.05% / 0.03% |
| W1 by kind: append / rewrite / compaction | 0.22 / 1.37 / 0.14 | 0.02 / 0.11 / 0.14 | 0.03 / 0.08 / 0.44 | 0.03 / 0.06 / 0.14 |
| W1 within median deciles 1-9, range | 0.13-0.37 | 0.014-0.052 | 0.015-0.040 | 0.019-0.044 |
| W1 in median decile 10 | 0.33 | 0.07 | 0.09 | 0.13 |
| session median within 1 token | 88.9% | 96.9% | 98.9% | 99.9% |

Harness, `w3_calls`, errors against held-out sessions (3 splits x 2 seeds):

| metric | Copilot floor | replay | before | after | TraceLab floor | sd | before | after |
|---|---|---|---|---|---|---|---|---|
| c_new_tokens | 0.009 | 0.011 | 0.322 | 0.018 | 0.110 | 0.060 | 0.106 | 0.107 |
| c_prompt | 0.006 | 0.012 | 0.123 | 0.036 | 0.056 | 0.019 | 0.071 | 0.066 |
| c_out_tokens | 0.005 | 0.007 | 0.020 | 0.010 | 0.100 | 0.033 | 0.108 | 0.100 |
| c_tool_wait | 0.005 | 0.005 | 0.019 | 0.010 | 0.068 | 0.036 | 0.096 | 0.085 |
| c_human_pause | 0.010 | 0.017 | 0.027 | 0.022 | 0.250 | 0.141 | 0.318 | 0.328 |
| f_new_tokens_med | 0.010 | 0.015 | 0.047 | 0.018 | 0.072 | 0.007 | 0.071 | 0.071 |
| joint_energy | 0.012 | 0.023 | 0.111 | 0.021 | 0.207 | 0.033 | 0.205 | 0.204 |
| hit_unbounded | 0.003 | 0.004 | 0.009 | 0.014 | 0.009 | 0.007 | 0.009 | 0.010 |
| hit_ttl1 | 0.004 | 0.003 | 0.025 | 0.020 | 0.048 | 0.026 | 0.057 | 0.057 |
| hit_ttl5 | 0.003 | 0.004 | 0.007 | 0.013 | 0.012 | 0.007 | 0.012 | 0.016 |
| hit_ttl60 | 0.003 | 0.003 | 0.007 | 0.014 | 0.008 | 0.009 | 0.007 | 0.008 |
| hit_by_pos | 0.003 | 0.005 | 0.014 | 0.015 | 0.015 | 0.004 | 0.017 | 0.016 |
| hit_vs_gap | 0.002 | 0.003 | 0.017 | 0.017 | 0.015 | 0.007 | 0.020 | 0.017 |
| kv_ttl5 | 0.013 | 0.022 | 0.098 | 0.032 | 0.125 | 0.057 | 0.129 | 0.129 |
| kv_session | 0.028 | 0.040 | 0.126 | 0.057 | 0.209 | 0.048 | 0.226 | 0.225 |

TraceLab: all 38 metrics are still good; the largest worsening is hit_ttl5 by 0.58 sd (0.012 ->
0.016, replay 0.016), then hit_ttl10 by 0.36 sd; the gains are hit_vs_gap (-0.33 sd), c_tool_wait
(-0.32), c_prompt (-0.27), c_out_tokens (-0.25), hit_by_pos (-0.24). The free-running hazard variant
is all-good as before (10.6% of sessions compact in sample against 9.8%); on Copilot rows it gives
8.5% against 9.2% real. Realization on TraceLab: compactions exact in 99.85%, the new-token median
off by more than 1% in 0.1% of sessions. `tests/sessions`: 76 pass (one new test with
Copilot-like rewrites).

## What remains on Copilot-Azure

- **The token-weighted hit ratios did not improve and are seed-dominated.** hit_unbounded 0.014,
  hit_ttl5 0.013, hit_lru 0.067 against 0.009 / 0.007 / 0.051 before; over the six split x seed
  runs they range 0.003-0.029, 0.003-0.036 and 0.006-0.19 (sd over runs 0.009, 0.014, 0.079, i.e.
  larger than the before/after differences and far larger than the floor's sd of 0.001-0.002). A
  handful of very long generated sessions carry them. An intermediate version without step 2's
  "compactions counted before the path" scored 0.009 / 0.006 / 0.037 on the same splits; I cannot
  tell that apart from seed noise with six runs, and kept the version that is right on TraceLab's
  pre-compaction prompts. More generator seeds per split would settle it.
- c_prompt 0.036 against replay 0.012. In sample the prompt W1 is 0.039 too, so it is the model,
  not the split. Not resolved. Suspects: the placement of rewrites (the rate is constant inside a
  session; really P(rewrite | previous call was one) is 0.15 against 0.29 otherwise), and the top
  decile of the session median (W1 0.07; sessions that alternate large drops and large re-appends:
  7% of Copilot sessions use more than one model under one session id).
- TTL misses carry too much token weight inside the generated sessions with long pauses: the share
  of pauses above 5 min is right (35%), so long pauses fall on larger prompts than in the data.
  Pause length is exchangeable across turns in the model.
- f_new_tokens_med 0.018 vs replay 0.015: the median is within 1 token in 97% of Copilot sessions;
  the rest are sessions where rewrites straddle the median. kv_session 0.057 vs replay 0.040.
- Pre-compaction prompt on TraceLab (count realized): q10/50/90 188K / 245K / 359K against
  187K / 229K / 247K real: the upper tail is still too long (overshoot by large increments in the
  sessions that need the tail raised to reach their compaction count).
- Nothing needs to change in `evaluate.py`. A metric it lacks: per-kind new tokens (append /
  rewrite / compaction) and the share of zero-new calls, which is what exposed the cause here.
