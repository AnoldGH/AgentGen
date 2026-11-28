# W3: call-sequence generator (`agentgen/sessions/calls.py`)

Written 2026-11-28. Everything below was run; numbers come from `out/w3_*/summary.csv`
(harness, 3 developer splits x 2 seeds) and `out/calls/validate.json`
(`python -m experiments.sessions.calls_validate`, fit on all of TraceLab).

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
