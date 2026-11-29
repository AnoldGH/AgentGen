# W6: steering the generator toward a target workload by reweighting donors

Code: `agentgen/sessions/target.py`, wiring in `agentgen/sessions/generate.py`.
Tests: `tests/sessions/test_target.py` (24).
Evaluation: `python -m experiments.sessions.target_check` (about 60 min on this machine;
`--quick` about 12 min; `--sections control,range,tailcap,cond,fanout`), tables in
`experiments/sessions/out/w6_target/`. All numbers below are from the full run: TraceLab,
developer split 0 of the evaluation protocol (6,127 training sessions, 1,931 held-out), default
generator (`knn_cov`, k = 20, h = 1.5, tail cap 1, default call model). Statistics "on generated
sessions" are recomputed by `phi.session_features` from the generated calls.

## Result in one paragraph

Reweighting the donor rows steers the generator, and what else moves is what the data's own
correlations predict. With weights solved on the training rows, 7 of 11 targets pass the control
check; the 4 that fail miss the targeted statistic because the smoothed bootstrap blurs the step
that a quantile or bucket target puts into the weights. With the same weights solved on what
the donors turn into (`calibrate="rows"` or `"sessions"`), all 11 pass: the targeted statistic
is within tolerance on generated sessions, and no other feature moves more than the data
predict (0 of 162 feature x target cells over, 0 under). The usable range is wide for medians
and shares (x1/64 to x64 on the duration median, x1/2 to x32 on the calls median) and
is limited by the support of the data and by the effective sample size, not by novelty. The tail
cap does not make tail targets near-copies; it is what keeps them from exploding.

## Target specification

A `Target` is a list of constraints on the reweighted donor population; every constraint is
linear in the weights, which is what lets several hold at once.

| constraint | meaning | example |
|---|---|---|
| `Mean(feature, value= \| factor=, scale="log")` | moment: geometric mean (`"log"`) or arithmetic mean (`"linear"`) | `Mean("calls", factor=2)` |
| `Quantile(feature, q, value= \| factor=)` | P(x <= value) = q | `Quantile("duration_s", 0.5, value=1800)` |
| `Shift(feature, factor, qs=deciles)` | distribution: every listed quantile multiplied by `factor` | `Shift("duration_s", 2)` |
| `Share(where, value= \| factor=, among=None)` | share of sessions in a bucket | `Share("compactions > 0", factor=2)` |
| `Mixture(feature, shares, edges=None)` | categorical mix or histogram | `Mixture("provider", {0: 0.5, 1: 0.5})` |

```python
t = Target([Quantile("duration_s", 0.5, value=1800),     # median session lasts 30 min
            Share("compacted", factor=2.0),              # twice as many sessions compact
            Mixture("provider", {0: 0.5, 1: 0.5})])      # provider mix 50/50
w, diag = solve_weights(model.features, t)                # raises TargetError when refused
sessions = generate_sessions(model, n, target=t, calibrate="sessions")
sessions = generate_sessions(model, n, cond="calls > 50 & provider == 1", cond_mode="reject")
```

- `factor=` is relative to the statistic of the real training rows.
- A NaN feature is "not defined for this session" (phi's NaN policy): every statistic is taken
  among the sessions where the feature is defined; the share of such sessions is not constrained.
- Buckets (`where=`, `cond=`) are conjunctions of comparisons on any column of the feature frame,
  written as a string (`"600 <= duration_s < 3600 & provider == 1"`), a dict
  (`{"duration_s": (600, 3600), "workload_type": {"debug", "refactor"}}`) or a boolean mask.
  Derived columns: `has_fanout`, `compacted`, `single_call`, `duration_min`, `calls_per_turn`.
  A label column added to `model.features` (a workload-type label) works like any other.
- `Target.from_spec([{"kind": "quantile", "feature": "duration_s", "q": 0.5, "value": 1800}, ...])`
  builds the same objects from JSON/YAML-style data.

## Solver: exponential tilting (entropy balancing)

`solve_weights` returns the weights closest to the base weights b (uniform by default) in
Kullback-Leibler divergence subject to the constraints. The solution is
w_i proportional to b_i exp(lambda . a_i), where a_i is the vector of constraint functions of
row i, and lambda minimizes the convex dual log sum_i b_i exp(lambda . a_i) (damped Newton,
plain numpy, dimension = number of constraints; a 9-constraint target on 6,127 rows takes
about 10 ms).

Why this and not the alternatives named in the plan:

- **Raking** handles only partitions (mixture targets). On those it converges to this same
  minimum-KL solution, so nothing is lost, and moments and quantiles come for free.
- **Minimum KL moves nothing it is not asked to move.** Inside a cell of a mixture target the
  relative weights are untouched (tested); a log-mean target gives w proportional to x^lambda
  (tested); a quantile target gives two weight levels split at the value. Everything else moves
  only through the data's own correlations, which is the control property we want.
- **Positive weights, proportional to the base**, so targets, buckets and user weights compose,
  and a bucket is the limiting case of a share target (share = 1 puts zero weight outside).
  Quadratic calibration (chi-square distance) is cheaper but gives negative weights when pushed.
- **Infeasibility is detectable**: the dual has a finite minimum exactly when the target is
  strictly inside the convex hull of the data.

Refusals (`TargetError`, or `(None, diagnostics)` with `on_refuse="return"`):

| status | when | example message |
|---|---|---|
| `outside_support` | one constraint cannot be met by any weights on these rows | `median(duration_s) = 7.66e+06 is above every available row of the data`; `share(has_fanout) = 0.3 cannot be reached: no available row is inside the cell` (TraceLab has no parent links) |
| `infeasible` | the constraints cannot hold together | `share(calls > 50) = 0.9` with `share(calls <= 50) = 0.5` |
| `ess_collapse` | the solution exists but its effective sample size is below `min_ess` | `effective sample size 40.0 is below min_ess = 161 (...); the furthest point toward the target that keeps it is 44% of the way: share(calls > 5000) = 0.2219` |

Diagnostics: status and reason, n, rows with positive weight, ESS = 1 / sum w^2 and ESS / n,
largest weight and its ratio to uniform, share of the mass on the top 1% of rows, KL, and per
constraint: target, achieved, base value, residual, met or not (tolerance 1e-6 on the
constraint's own scale: probability or log-mean), plus warnings (for instance a quantile that
falls in a gap of the reweighted data and is therefore not unique).

**ESS threshold.** `min_ess` defaults to max(50, 2% of the training rows) (123 on this split,
50 on the 393 Weka roots). It is set from the sweeps below: targets with ESS above about 2% of
the rows are hit and keep the novelty ratio of the unweighted generator, the ones below it
mostly miss or reuse a handful of donors. It can be overridden per call (`min_ess=0` disables).
ESS does not see everything: an arithmetic-mean target on a heavy-tailed feature
(`Mean("calls", factor=2, scale="linear")`) keeps ESS at 94% of n while one 21,351-call session
gets 22 times the uniform weight, because the mean is carried by a handful of sessions. The
diagnostics report the largest weight for this reason; use the geometric mean or a quantile for
calls, duration and token counts.

## Conditioning by bucket (`cond`)

`bucket_weights(features, B)` is `solve_weights` with the single constraint `Share(B, 1.0)`:
zero weight outside B, base weights unchanged inside (tested). `generate_sessions(model, n,
cond=B)` uses it, and `cond` and `target` compose (the target is then solved inside the bucket,
with `factor=` relative to the bucket). Buckets with fewer effective rows than `min_ess` are
refused (`calls > 2000`: 21 training rows).

Share of sessions inside the bucket (1,000 generated sessions per bucket; `acceptance` is the share of sampled rows kept by rejection):

| bucket | training rows | share of training | status | in bucket: sampled rows | generated (donor mode) | acceptance (reject mode) | generated (reject mode) | duplicate donors |
|---|---|---|---|---|---|---|---|---|
| 600 <= duration_s < 3600 | 985 | 0.161 | ok | 0.587 | 0.561 | 0.585 | 0.983 | 0.389 |
| duration_s >= 3600 | 1.17e+03 | 0.19 | ok | 0.852 | 0.863 | 0.853 | 1 | 0.325 |
| duration_s < 60 | 1.22e+03 | 0.199 | ok | 0.834 | 0.829 | 0.834 | 0.993 | 0.328 |
| calls > 50 | 1.38e+03 | 0.225 | ok | 0.871 | 0.867 | 0.871 | 1 | 0.295 |
| calls <= 5 | 1.46e+03 | 0.238 | ok | 0.905 | 0.887 | 0.904 | 1 | 0.295 |
| 5 < calls <= 50 | 3.29e+03 | 0.537 | ok | 0.849 | 0.844 | 0.848 | 1 | 0.142 |
| compacted | 650 | 0.106 | ok | 1 | 0.999 | 1 | 1 | 0.498 |
| provider == 1 | 2.09e+03 | 0.341 | ok | 1 | 1 | 1 | 1 | 0.203 |
| calls > 50 & provider == 1 | 669 | 0.109 | ok | 0.887 | 0.906 | 0.882 | 1 | 0.492 |
| tool_wait_med_s >= 1 | 1.95e+03 | 0.318 | ok | 0.878 | 0.88 | 0.88 | 1 | 0.216 |
| calls > 2000 | 21 | 0.00343 | ess_collapse |  |  |  |  |  |

- Buckets on features the bootstrap copies or inherits (provider, compacted, labels, has-fanout) are exact with weights alone.
- Buckets on perturbed features leak at their edges: 83 to 91% of generated sessions stay inside a one-sided bucket, 56% inside the two-sided duration bucket. `cond_mode="reject"` redraws the sampled rows that left (acceptance 58 to 90%); the generated sessions are then 98 to 100% inside, the rest being the call model's small duration error.

## Calibration: what the weights are solved on

By default the constraints hold on the weighted training rows. The generator then perturbs the
donor and realises it as calls, so the statistic of the generated sessions can drift. Passing
`pilot=` rows to `solve_weights` (or `calibrate="rows" | "sessions"` to `generate_sessions`)
solves the same exponential tilt, along the donors' own constraint functions, so that the
constraints hold on what the donors turn into: `generate.pilot(model, "rows")` draws 8
smoothed-bootstrap rows per training row (0.5 s), `generate.pilot(model, "sessions")` generates
2 sessions per training row and recomputes their features (about 60 s, cached on the model).
The tolerance is then the Monte-Carlo error of the pilot, 2 / sqrt(pilot rows) (0.009 and 0.018
in probability units here).

What did not work: tilting along per-donor pilot AVERAGES of the constraint functions (the
exact minimum-KL problem on the realised population). With a few pilot rows per donor the
weights chase the pilot noise and the constraint does not hold on fresh draws (duration x0.5:
126.9 s generated against a target of 109.2, the same as with no calibration). Keeping the
weights a function of the donor's own values and using the pilot only to read the statistics
removes that bias. A plain fixed-point iteration on the targets diverged on the 9-decile
target; the calibrated solve is a Levenberg-Marquardt least-squares on the constraint
residuals, started at the plain solution and stopped once inside a quarter of the tolerance.

## Control check (the acceptance test)

Targets: single-dimension shifts and one combined target. For each, 3 runs of 3,000 generated
sessions with the weights; the unweighted generator is 6 runs of 3,000.

- **(i) Targeted statistic** on generated sessions against the target value. Tolerance:
  |ln(generated / target)| <= 0.15 for medians, quantiles and geometric means; 0.02 absolute
  for shares. (For scale: the seed-to-seed sd of the unweighted generator's median duration is
  6.5%, of its compaction share 0.7 points.)
- **(ii) Every other feature**: W1 distance between the targeted runs and the unweighted runs on
  a comparison scale (log10(x + 0.01 s) for times, log10(1 + x) for counts and tokens, linear
  for shares and provider), against (a) the seed-to-seed noise of the unweighted generator
  (threshold = mean + 2 sd of the 15 pairwise distances) and (b) the move expected from the
  data's own correlation, i.e. the W1 distance between the weighted and the unweighted REAL
  training rows. Verdict per feature: `noise` (move <= threshold); `corr` (above the threshold
  and within +-25% of the expected move, plus the threshold); `OVER` (more than that); `under`
  (the generator moved less than 75% of the expected move, minus the threshold).
- A target **passes** when (i) is within tolerance and no feature is `OVER`.

| target | weights solved on | ESS | targeted statistic (worst): target | generated | error | others: noise | corr | under | OVER | novelty ratio | duplicate donors | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| duration x0.5 | training rows (plain) | 5571 | median(duration_s) = 109.2 | 133.2 | +0.199 | 3 | 12 | 0 | 0 | 0.87 | 0.23 | **FAIL** |
| duration x0.5 | sampled rows | 5180 | median(duration_s) = 109.2 | 108.5 | -0.007 | 3 | 12 | 0 | 0 | 0.87 | 0.24 | pass |
| duration x0.5 | generated sessions | 5182 | median(duration_s) = 109.2 | 108.8 | -0.004 | 3 | 12 | 0 | 0 | 0.87 | 0.24 | pass |
| duration x2 | training rows (plain) | 5842 | median(duration_s) = 436.9 | 414.7 | -0.052 | 7 | 8 | 0 | 0 | 0.89 | 0.22 | pass |
| duration x2 | sampled rows | 5765 | median(duration_s) = 436.9 | 468.1 | +0.069 | 5 | 10 | 0 | 0 | 0.86 | 0.22 | pass |
| duration x2 | generated sessions | 5794 | median(duration_s) = 436.9 | 448.8 | +0.027 | 5 | 10 | 0 | 0 | 0.89 | 0.23 | pass |
| duration dist x0.5 | training rows (plain) | 4755 | q0.9(duration_s) = 7071 | 9578 | +0.303 | 4 | 11 | 0 | 0 | 0.91 | 0.25 | **FAIL** |
| duration dist x0.5 | sampled rows | 2897 | q0.2(duration_s) = 30.16 | 32.86 | +0.086 | 3 | 12 | 0 | 0 | 0.93 | 0.33 | pass |
| duration dist x0.5 | generated sessions | 4012 | q0.7(duration_s) = 456.9 | 488.3 | +0.066 | 3 | 12 | 0 | 0 | 0.95 | 0.27 | pass |
| duration dist x2 | training rows (plain) | 5379 | q0.2(duration_s) = 120.6 | 97.07 | -0.217 | 3 | 12 | 0 | 0 | 0.90 | 0.24 | **FAIL** |
| duration dist x2 | sampled rows | 2623 | q0.8(duration_s) = 6233 | 6814 | +0.089 | 3 | 12 | 0 | 0 | 0.93 | 0.38 | pass |
| duration dist x2 | generated sessions | 4718 | q0.8(duration_s) = 6233 | 5574 | -0.112 | 4 | 11 | 0 | 0 | 0.92 | 0.25 | pass |
| calls x2 | training rows (plain) | 5296 | median(calls) = 30 | 27 | -0.105 | 3 | 12 | 0 | 0 | 0.88 | 0.23 | pass |
| calls x2 | sampled rows | 5064 | median(calls) = 30 | 30.83 | +0.027 | 1 | 14 | 0 | 0 | 0.87 | 0.24 | pass |
| calls x2 | generated sessions | 5108 | median(calls) = 30 | 29.83 | -0.006 | 3 | 12 | 0 | 0 | 0.90 | 0.24 | pass |
| calls gmean x2 | training rows (plain) | 5129 | gmean(calls) = 33.23 | 32.62 | -0.018 | 2 | 13 | 0 | 0 | 0.90 | 0.24 | pass |
| calls gmean x2 | sampled rows | 5147 | gmean(calls) = 33.23 | 32.56 | -0.020 | 2 | 13 | 0 | 0 | 0.89 | 0.24 | pass |
| calls gmean x2 | generated sessions | 5151 | gmean(calls) = 33.23 | 32.77 | -0.014 | 2 | 13 | 0 | 0 | 0.90 | 0.24 | pass |
| tool wait x2 | training rows (plain) | 6027 | median(tool_wait_med_s) = 0.29 | 0.2793 | -0.037 | 15 | 0 | 0 | 0 | 0.87 | 0.21 | pass |
| tool wait x2 | sampled rows | 6038 | median(tool_wait_med_s) = 0.29 | 0.2742 | -0.056 | 14 | 1 | 0 | 0 | 0.86 | 0.22 | pass |
| tool wait x2 | generated sessions | 6046 | median(tool_wait_med_s) = 0.29 | 0.2732 | -0.060 | 15 | 0 | 0 | 0 | 0.87 | 0.22 | pass |
| compaction share x2 | training rows (plain) | 5477 | share(compacted) = 0.2122 | 0.2166 | +0.004 | 4 | 11 | 0 | 0 | 0.90 | 0.23 | pass |
| compaction share x2 | sampled rows | 5477 | share(compacted) = 0.2122 | 0.2166 | +0.004 | 4 | 11 | 0 | 0 | 0.90 | 0.23 | pass |
| compaction share x2 | generated sessions | 5477 | share(compacted) = 0.2122 | 0.2166 | +0.004 | 4 | 11 | 0 | 0 | 0.90 | 0.23 | pass |
| provider mix flipped | training rows (plain) | 4219 | share(provider == 0) = 0.3406 | 0.3364 | -0.004 | 2 | 13 | 0 | 0 | 0.88 | 0.28 | pass |
| provider mix flipped | sampled rows | 4219 | share(provider == 0) = 0.3406 | 0.3364 | -0.004 | 2 | 13 | 0 | 0 | 0.88 | 0.28 | pass |
| provider mix flipped | generated sessions | 4219 | share(provider == 0) = 0.3406 | 0.3364 | -0.004 | 2 | 13 | 0 | 0 | 0.88 | 0.28 | pass |
| calls>50 share x2 | training rows (plain) | 4750 | share(calls > 50) = 0.4495 | 0.4244 | -0.025 | 1 | 14 | 0 | 0 | 0.89 | 0.25 | **FAIL** |
| calls>50 share x2 | sampled rows | 4404 | share(calls > 50) = 0.4495 | 0.4534 | +0.004 | 0 | 15 | 0 | 0 | 0.89 | 0.27 | pass |
| calls>50 share x2 | generated sessions | 4466 | share(calls > 50) = 0.4495 | 0.454 | +0.005 | 1 | 14 | 0 | 0 | 0.88 | 0.26 | pass |
| combined | training rows (plain) | 5134 | median(tool_wait_med_s) = 0.29 | 0.3116 | +0.072 | 3 | 9 | 0 | 0 | 0.87 | 0.24 | pass |
| combined | sampled rows | 5139 | median(duration_s) = 436.9 | 458.9 | +0.049 | 3 | 9 | 0 | 0 | 0.87 | 0.24 | pass |
| combined | generated sessions | 5145 | median(duration_s) = 436.9 | 455.2 | +0.041 | 3 | 9 | 0 | 0 | 0.87 | 0.24 | pass |

(error: ln ratio for medians and geometric means, absolute difference for shares; for the
decile and combined targets the worst constraint. Unweighted generator: novelty ratio 0.88,
duplicate donors 0.21 at 3,000 draws from 6,127 rows.)

Reading it:

- **Plain weights: 7 of 11 pass.** The four failures all miss the targeted statistic, none
  moves another feature too much: duration median x0.5 (133 s against 109, +22%), the two
  decile targets (worst decile 30% and 22% off) and the share of sessions with more than 50
  calls (42.4% against 44.9%).
- **Calibrated weights: 11 of 11 pass**, on rows and on sessions alike. Calibration costs
  little ESS for a single constraint (5,571 -> 5,180) and more for the nine deciles (4,755 ->
  2,897 on rows, 4,012 on sessions): matching nine quantiles after blur is a deconvolution.
- **No feature is over or under in any of the 33 runs.** Of the 162 feature x target cells
  per calibration (targeted features excluded), about 45 are within noise and about 117 move
  with the data: for those the generated move is 1.04 times the expected one in the median
  (interquartile range 0.97 to 1.13). The largest ratios are on tool shares whose moves are a
  few thousandths, at the noise threshold.
- **Tool-wait is the clean dimension**: doubling its median leaves all 15 other features within
  noise, because it is nearly uncorrelated with the rest (expected moves <= 0.02).
- **Duration, calls, compaction and provider are entangled in the data**, and the generator
  reproduces that: doubling the median calls moves duration by 0.38 dex (expected 0.35), turns
  by 0.14 (0.12), compactions by 0.05 (0.04); flipping the provider mix moves tool-wait by 0.18
  (0.20) and the exec/read tool shares by 0.15 / 0.12 (0.15 / 0.12), because the two providers'
  agents behave differently. A user who wants "longer sessions with the same number of calls"
  must say so with a second constraint (`Mean("calls", factor=1)`), which the solver then
  holds while it moves the first.

Per-feature moves (weights solved on sessions; generated move / expected move, W1 on the
comparison scale):

| feature | duration x0.5 | duration x2 | calls x2 | tool wait x2 | compaction share x2 | provider mix flipped | combined |
|---|---|---|---|---|---|---|---|
| turns | 0.077/0.077 corr | 0.072/0.067 corr | 0.135/0.122 corr | 0.014/0.005 noise | 0.107/0.098 corr | 0.092/0.085 corr | 0.122/0.120 corr |
| calls | 0.162/0.164 corr | 0.107/0.106 corr | 0.236/0.231 target | 0.021/0.008 noise | 0.146/0.136 corr | 0.097/0.100 corr | 0.167/0.164 corr |
| duration_s | 0.333/0.333 target | 0.227/0.215 target | 0.377/0.350 corr | 0.037/0.011 noise | 0.228/0.202 corr | 0.174/0.158 corr | 0.273/0.258 target |
| new_tokens_med | 0.044/0.033 corr | 0.036/0.033 corr | 0.073/0.071 corr | 0.019/0.005 noise | 0.029/0.021 corr | 0.041/0.033 corr | 0.033/0.028 corr |
| first_prompt | 0.023/0.018 noise | 0.023/0.013 noise | 0.027/0.018 noise | 0.017/0.004 noise | 0.026/0.016 noise | 0.041/0.040 corr | 0.018/0.009 noise |
| out_tokens_med | 0.095/0.098 corr | 0.032/0.038 noise | 0.062/0.055 corr | 0.017/0.006 noise | 0.030/0.024 noise | 0.082/0.083 corr | 0.052/0.051 corr |
| tool_wait_med_s | 0.040/0.032 noise | 0.040/0.027 noise | 0.050/0.047 noise | 0.105/0.110 target | 0.031/0.024 noise | 0.177/0.198 corr | 0.093/0.098 target |
| human_pause_med_s | 0.065/0.070 noise | 0.103/0.059 corr | 0.080/0.052 noise | 0.063/0.019 noise | 0.097/0.058 corr | 0.057/0.043 noise | 0.079/0.042 noise |
| tool_share_agent | 0.004/0.004 corr | 0.004/0.003 corr | 0.006/0.005 corr | 0.002/0.001 noise | 0.005/0.003 corr | 0.003/0.003 noise | 0.003/0.002 noise |
| tool_share_exec | 0.040/0.036 corr | 0.014/0.017 corr | 0.029/0.034 corr | 0.010/0.009 noise | 0.017/0.017 corr | 0.148/0.145 corr | 0.067/0.070 corr |
| tool_share_edit | 0.019/0.015 corr | 0.014/0.013 corr | 0.023/0.021 corr | 0.005/0.002 noise | 0.015/0.010 corr | 0.008/0.006 corr | 0.013/0.009 corr |
| tool_share_read | 0.046/0.043 corr | 0.019/0.026 corr | 0.044/0.046 corr | 0.009/0.005 noise | 0.025/0.026 corr | 0.122/0.123 corr | 0.068/0.070 corr |
| tool_share_other | 0.017/0.011 corr | 0.005/0.004 noise | 0.008/0.008 corr | 0.003/0.004 noise | 0.005/0.003 noise | 0.017/0.015 corr | 0.010/0.008 corr |
| compactions | 0.019/0.016 corr | 0.015/0.014 corr | 0.046/0.040 corr | 0.007/0.002 noise | 0.067/0.062 target | 0.040/0.037 corr | 0.062/0.064 target |
| cacheable_share | 0.068/0.069 corr | 0.028/0.030 corr | 0.055/0.054 corr | 0.008/0.003 noise | 0.020/0.020 corr | 0.030/0.030 corr | 0.036/0.033 corr |
| provider | 0.041/0.039 corr | 0.020/0.025 noise | 0.034/0.039 corr | 0.013/0.016 noise | 0.039/0.043 corr | 0.324/0.319 target | 0.155/0.159 target |

Seed-to-seed noise thresholds used above, and the distance between the real training rows and
the unweighted generator for reference (the generator's own error, which reweighting does not
change):

| feature | seed-to-seed W1 (mean) | sd | noise threshold (mean + 2 sd) | real vs unweighted generator W1 |
|---|---|---|---|---|
| turns | 0.015 | 0.0049 | 0.024 | 0.015 |
| calls | 0.02 | 0.005 | 0.03 | 0.02 |
| duration_s | 0.045 | 0.0092 | 0.064 | 0.053 |
| new_tokens_med | 0.018 | 0.0034 | 0.025 | 0.041 |
| first_prompt | 0.02 | 0.0067 | 0.033 | 0.035 |
| out_tokens_med | 0.02 | 0.0096 | 0.039 | 0.056 |
| tool_wait_med_s | 0.031 | 0.011 | 0.052 | 0.087 |
| human_pause_med_s | 0.058 | 0.014 | 0.087 | 0.14 |
| tool_share_agent | 0.0022 | 0.00066 | 0.0035 | 0.0024 |
| tool_share_exec | 0.0075 | 0.0029 | 0.013 | 0.016 |
| tool_share_edit | 0.0033 | 0.00093 | 0.0052 | 0.011 |
| tool_share_read | 0.0071 | 0.0018 | 0.011 | 0.019 |
| tool_share_other | 0.0039 | 0.0015 | 0.0068 | 0.0094 |
| compactions | 0.0071 | 0.0033 | 0.014 | 0.0018 |
| cacheable_share | 0.0065 | 0.0027 | 0.012 | 0.0096 |
| provider | 0.012 | 0.0067 | 0.025 | 0.00079 |

## Does the smoothed bootstrap blur the target?

Yes, for targets that put a step into the weights; no, for smooth tilts and for features the
bootstrap copies.

| target | statistic | target value | weighted real rows | sampled feature rows | generated sessions | generated, calibrated on sessions |
|---|---|---|---|---|---|---|
| target | statistic | target value | weighted real rows | sampled feature rows | generated sessions | generated, calibrated on sessions |
|---|---|---|---|---|---|---|
| duration x0.5 | median(duration_s) | 109.2 | 109.3 | 129.7 | 133.2 | 108.8 |
| duration x2 | median(duration_s) | 436.9 | 436.8 | 418.4 | 414.7 | 448.8 |
| duration dist x0.5 | q0.9(duration_s) | 7071 | 7070 | 9296 | 9578 | 7555 |
| duration dist x2 | q0.2(duration_s) | 120.6 | 120.6 | 92.1 | 97.07 | 111.4 |
| calls x2 | median(calls) | 30 | 30.32 | 27 | 27 | 29.83 |
| calls gmean x2 | gmean(calls) | 33.23 | 33.23 | 33.44 | 32.62 | 32.77 |
| tool wait x2 | median(tool_wait_med_s) | 0.29 | 0.2904 | 0.3059 | 0.2793 | 0.2732 |
| compaction share x2 | share(compacted) | 0.2122 | 0.2122 | 0.2096 | 0.2166 | 0.2166 |
| provider mix flipped | share(provider == 1) | 0.6594 | 0.6594 | 0.6595 | 0.6636 | 0.6636 |
| calls>50 share x2 | share(calls > 50) | 0.4495 | 0.4495 | 0.4223 | 0.4244 | 0.454 |

- A quantile or bucket target gives two weight levels split at a value. The bootstrap moves
  rows across the split, and more of them leave the heavier side than enter it, so the
  statistic falls back toward the unweighted one: by 19% for duration x0.5, 4% for duration x2
  (the direction and size depend on the local density), 10% for calls x2, 2.7 points for the
  share above 50 calls. For the decile target the two ends suffer most (q0.9 +31%, q0.2 -24%).
- A log-mean target tilts smoothly (w proportional to x^lambda) and symmetric noise in log
  space preserves the mean of the log: geometric mean of calls 33.2 -> 33.4 -> 32.6.
- Provider is copied from the donor and compaction is inherited: no blur (0.340 -> 0.340 ->
  0.336; 0.212 -> 0.210 -> 0.217).
- Most of the drift happens in the bootstrap, not in the call model: the generated value is
  close to the sampled-row value in every line (the call model realises the sampled calls and
  compactions exactly and the duration closely). That is why calibrating on sampled rows, which
  costs half a second, does as well as calibrating on generated sessions here. Calibrating on
  sessions is the safe default when the targeted feature is one the call model reproduces with
  a bias (tool-wait median: 0.185 s from the unweighted generator against 0.145 s in the data).

## How far can each dimension be pushed?

One sweep per dimension, weights calibrated on generated sessions (`min_ess` disabled so that the
collapse is visible), one run of up to 4,000 sessions per point (fewer when the target makes
sessions long: the run is capped at 600,000 calls). Columns: target error on generated sessions
(ln ratio or share difference; `within` uses the control-check tolerances); ESS and the largest
weight; the share of generated sessions whose donor had already been used in that run, and its
expectation at 1,000 draws; the median distance of a generated session to its nearest training
row, the same for HELD-OUT real sessions reweighted with the same tilt (`tilt_weights`), and
their ratio. The unweighted generator has a novelty ratio of 0.88 and 26% duplicate donors at
4,000 draws (8% at 1,000). `usable` = within tolerance, ESS >= max(50, 2% of rows), novelty ratio
in [0.5, 2].

**duration median**

| factor | weights | target | generated | error | within | ESS | max w / uniform | n generated | duplicate donors | dup. expected at 1000 draws | NN median | NN held-out, same tilt | novelty ratio | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0156 | cal. | 3.41 | 3.25 | -0.0493 | yes | 392 | 22.2 | 4e+03 | 0.703 | 0.519 | 0.246 | 0.366 | 0.673 | yes |
| 0.0625 | cal. | 13.7 | 16.6 | 0.196 | NO | 1.57e+03 | 6.81 | 4e+03 | 0.478 | 0.232 | 0.445 | 0.626 | 0.712 | no |
| 0.25 | cal. | 54.6 | 55.7 | 0.0204 | yes | 3.14e+03 | 3.07 | 4e+03 | 0.383 | 0.138 | 0.588 | 0.656 | 0.896 | yes |
| 4 | cal. | 874 | 798 | -0.091 | yes | 5.06e+03 | 1.69 | 4e+03 | 0.291 | 0.0915 | 0.82 | 0.929 | 0.882 | yes |
| 16 | cal. | 3.5e+03 | 3.14e+03 | -0.107 | yes | 3.4e+03 | 2.84 | 3.12e+03 | 0.315 | 0.129 | 0.935 | 1.04 | 0.902 | yes |
| 64 | cal. | 1.4e+04 | 1.38e+04 | -0.0147 | yes | 1.81e+03 | 5.61 | 1.95e+03 | 0.349 | 0.212 | 1.05 | 1.16 | 0.904 | yes |
| 256 | cal. | 5.59e+04 | 4.04e+04 | -0.325 | NO | 783 | 12.7 | 1.25e+03 | 0.393 | 0.362 | 1.17 | 1.26 | 0.935 | no |
| 1.02e+03 | cal. | 2.24e+05 | 1.69e+05 | -0.278 | NO | 248 | 38.4 | 793 | 0.511 | 0.548 | 1.26 | 1.36 | 0.924 | no |
| 4.1e+03 | cal. | 8.95e+05 | 1.1e+06 | 0.21 | NO | 54.7 | 154 | 599 | 0.703 | 0.705 | 1.26 | 1.42 | 0.887 | no |

**duration distribution (deciles)**

| factor | weights | target | generated | error | within | ESS | max w / uniform | n generated | duplicate donors | dup. expected at 1000 draws | NN median | NN held-out, same tilt | novelty ratio | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0625 | cal. | 13.7 | 14.3 | -0.15 | NO | 838 | 21 | 4e+03 | 0.57 | 0.33 | 0.454 | 0.605 | 0.751 | no |
| 0.25 | cal. | 54.6 | 53.9 | -0.171 | NO | 1.4e+03 | 15.3 | 4e+03 | 0.445 | 0.22 | 0.669 | 0.664 | 1.01 | no |
| 4 | cal. | 874 | 864 | -0.0947 | yes | 3.43e+03 | 3 | 4e+03 | 0.381 | 0.13 | 0.837 | 0.903 | 0.927 | yes |
| 16 | cal. | 3.5e+03 | 3.76e+03 | 0.12 | yes | 1.61e+03 | 7.32 | 2.6e+03 | 0.451 | 0.24 | 1.07 | 1.11 | 0.96 | yes |
| 64 | cal. | 1.4e+04 | 1.32e+04 | -0.227 | NO | 915 | 21.3 | 1.56e+03 | 0.461 | 0.345 | 1.18 | 1.27 | 0.931 | no |

**calls median**

| factor | weights | target | generated | error | within | ESS | max w / uniform | n generated | duplicate donors | dup. expected at 1000 draws | NN median | NN held-out, same tilt | novelty ratio | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.125 | cal. | 1.88 | 1.5 | -0.223 | NO | 1.86e+03 | 6.05 | 4e+03 | 0.454 | 0.204 | 0.401 | 0.585 | 0.686 | no |
| 0.25 | cal. | 3.75 | 3 | -0.223 | NO | 3.22e+03 | 3.13 | 4e+03 | 0.38 | 0.135 | 0.59 | 0.718 | 0.823 | no |
| 0.5 | cal. | 7.5 | 7 | -0.069 | yes | 5.03e+03 | 1.7 | 4e+03 | 0.298 | 0.092 | 0.641 | 0.762 | 0.841 | yes |
| 2 | cal. | 30 | 30 | 0 | yes | 5.11e+03 | 1.66 | 4e+03 | 0.284 | 0.0908 | 0.787 | 0.87 | 0.905 | yes |
| 4 | cal. | 60 | 58 | -0.0339 | yes | 3.51e+03 | 2.73 | 3.03e+03 | 0.302 | 0.125 | 0.905 | 0.981 | 0.922 | yes |
| 8 | cal. | 120 | 121 | 0.0124 | yes | 2.13e+03 | 4.72 | 1.96e+03 | 0.31 | 0.188 | 0.986 | 1.07 | 0.921 | yes |
| 16 | cal. | 240 | 216 | -0.108 | yes | 1.19e+03 | 8.66 | 1.25e+03 | 0.322 | 0.281 | 1.01 | 1.19 | 0.847 | yes |
| 32 | cal. | 480 | 436 | -0.0961 | yes | 543 | 18.4 | 751 | 0.369 | 0.427 | 1.03 | 1.23 | 0.84 | yes |
| 64 | cal. | 960 | 820 | -0.158 | NO | 239 | 41.7 | 459 | 0.427 | 0.534 | 1.11 | 1.35 | 0.822 | no |

**calls geometric mean**

| factor | weights | target | generated | error | within | ESS | max w / uniform | n generated | duplicate donors | dup. expected at 1000 draws | NN median | NN held-out, same tilt | novelty ratio | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.125 | cal. | 2.08 | 2.1 | 0.0102 | yes | 1.45e+03 | 6.52 | 4e+03 | 0.564 | 0.258 | 0.364 | 0.461 | 0.789 | yes |
| 0.25 | cal. | 4.15 | 4.24 | 0.0201 | yes | 3.03e+03 | 3.76 | 4e+03 | 0.397 | 0.142 | 0.504 | 0.632 | 0.798 | yes |
| 0.5 | cal. | 8.31 | 8.28 | -0.00285 | yes | 5.09e+03 | 2.03 | 4e+03 | 0.296 | 0.0912 | 0.599 | 0.711 | 0.842 | yes |
| 2 | cal. | 33.2 | 34 | 0.0225 | yes | 5.15e+03 | 5.03 | 3.25e+03 | 0.247 | 0.0899 | 0.794 | 0.865 | 0.918 | yes |
| 4 | cal. | 66.5 | 67.2 | 0.0109 | yes | 3.1e+03 | 18.6 | 1.56e+03 | 0.21 | 0.134 | 0.912 | 0.978 | 0.933 | yes |
| 8 | cal. | 133 | 128 | -0.0339 | yes | 1.43e+03 | 54.4 | 800 | 0.165 | 0.214 | 0.988 | 1.11 | 0.893 | yes |
| 16 | cal. | 266 | 280 | 0.0512 | yes | 554 | 135 | 438 | 0.21 | 0.322 | 1.06 | 1.26 | 0.842 | yes |
| 32 | cal. | 532 | 513 | -0.0352 | yes | 193 | 295 | 252 | 0.234 | 0.444 | 1.15 | 1.41 | 0.816 | yes |

**tool-wait median**

| factor | weights | target | generated | error | within | ESS | max w / uniform | n generated | duplicate donors | dup. expected at 1000 draws | NN median | NN held-out, same tilt | novelty ratio | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0625 | cal. | 0.00906 | 0.0101 | 0.104 | yes | 881 | 13.5 | 4e+03 | 0.557 | 0.326 | 0.579 | 0.864 | 0.67 | yes |
| 0.25 | cal. | 0.0362 | 0.0401 | 0.102 | yes | 2.74e+03 | 3.74 | 4e+03 | 0.411 | 0.154 | 0.61 | 0.689 | 0.886 | yes |
| 4 | cal. | 0.58 | 0.542 | -0.0682 | yes | 5.79e+03 | 1.32 | 4e+03 | 0.274 | 0.0813 | 0.726 | 0.817 | 0.888 | yes |
| 16 | cal. | 2.32 | 2.29 | -0.0129 | yes | 4.91e+03 | 1.84 | 4e+03 | 0.299 | 0.094 | 0.707 | 0.846 | 0.836 | yes |
| 64 | cal. | 9.28 | 9.01 | -0.0297 | yes | 2.42e+03 | 4.45 | 4e+03 | 0.435 | 0.169 | 0.674 | 0.826 | 0.817 | yes |
| 256 | cal. | 37.1 | 37.3 | 0.0056 | yes | 768 | 17 | 4e+03 | 0.556 | 0.338 | 0.611 | 0.888 | 0.688 | yes |
| 1.02e+03 | cal. | 148 | 183 | 0.212 | NO | 93.5 | 125 | 4e+03 | 0.748 | 0.58 | 0.525 | 1.3 | 0.405 | no |

**compaction share**

| share | weights | target | generated | error | within | ESS | max w / uniform | n generated | duplicate donors | dup. expected at 1000 draws | NN median | NN held-out, same tilt | novelty ratio | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.01 | cal. | 0.01 | 0.0127 | 0.00275 | yes | 5.58e+03 | 1.11 | 4e+03 | 0.281 | 0.0843 | 0.647 | 0.742 | 0.873 | yes |
| 0.03 | cal. | 0.03 | 0.0315 | 0.0015 | yes | 5.77e+03 | 1.09 | 4e+03 | 0.282 | 0.0817 | 0.654 | 0.751 | 0.871 | yes |
| 0.2 | cal. | 0.2 | 0.216 | 0.0162 | yes | 5.61e+03 | 1.89 | 4e+03 | 0.281 | 0.0835 | 0.73 | 0.832 | 0.878 | yes |
| 0.4 | cal. | 0.4 | 0.391 | -0.00936 | yes | 3.21e+03 | 3.77 | 2.63e+03 | 0.262 | 0.133 | 0.848 | 0.964 | 0.879 | yes |
| 0.6 | cal. | 0.6 | 0.622 | 0.0215 | NO | 1.72e+03 | 5.66 | 1.83e+03 | 0.357 | 0.222 | 0.983 | 1.13 | 0.871 | no |
| 0.8 | cal. | 0.8 | 0.799 | -0.00142 | yes | 1.01e+03 | 7.54 | 1.4e+03 | 0.426 | 0.343 | 1.07 | 1.29 | 0.829 | yes |
| 0.9 | cal. | 0.9 | 0.889 | -0.0113 | yes | 801 | 8.48 | 1.26e+03 | 0.47 | 0.414 | 1.12 | 1.37 | 0.822 | yes |
| 0.97 | cal. | 0.97 | 0.971 | 0.00099 | yes | 691 | 9.14 | 1.17e+03 | 0.509 | 0.466 | 1.16 | 1.41 | 0.822 | yes |

**provider share (openai)**

| share | weights | target | generated | error | within | ESS | max w / uniform | n generated | duplicate donors | dup. expected at 1000 draws | NN median | NN held-out, same tilt | novelty ratio | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.005 | cal. | 0.005 | 0.00525 | 0.00025 | yes | 4.08e+03 | 1.51 | 4e+03 | 0.352 | 0.113 | 0.661 | 0.75 | 0.881 | yes |
| 0.03 | cal. | 0.03 | 0.032 | -0.002 | yes | 4.29e+03 | 1.47 | 4e+03 | 0.341 | 0.108 | 0.659 | 0.751 | 0.877 | yes |
| 0.1 | cal. | 0.1 | 0.102 | -0.0025 | yes | 4.87e+03 | 1.36 | 4e+03 | 0.306 | 0.0955 | 0.67 | 0.761 | 0.881 | yes |
| 0.5 | cal. | 0.5 | 0.506 | -0.00625 | yes | 5.5e+03 | 1.47 | 4e+03 | 0.278 | 0.085 | 0.728 | 0.8 | 0.909 | yes |
| 0.7 | cal. | 0.7 | 0.7 | -0.00025 | yes | 3.89e+03 | 2.06 | 4e+03 | 0.35 | 0.116 | 0.732 | 0.82 | 0.893 | yes |
| 0.9 | cal. | 0.9 | 0.901 | -0.00125 | yes | 2.56e+03 | 2.64 | 4e+03 | 0.479 | 0.17 | 0.743 | 0.834 | 0.891 | yes |
| 0.97 | cal. | 0.97 | 0.972 | -0.00225 | yes | 2.22e+03 | 2.85 | 4e+03 | 0.53 | 0.194 | 0.76 | 0.837 | 0.909 | yes |
| 0.995 | cal. | 0.995 | 0.996 | -0.0005 | yes | 2.11e+03 | 2.92 | 4e+03 | 0.552 | 0.203 | 0.762 | 0.837 | 0.91 | yes |

**share with calls > 50**

| share | weights | target | generated | error | within | ESS | max w / uniform | n generated | duplicate donors | dup. expected at 1000 draws | NN median | NN held-out, same tilt | novelty ratio | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.02 | plain | 0.02 | 0.0615 | 0.0415 | NO | 4.94e+03 | 1.26 | 4e+03 | 0.314 | 0.0945 | 0.612 | 0.679 | 0.9 | no |
| 0.05 | cal. | 0.05 | 0.0555 | 0.0055 | yes | 4.83e+03 | 1.28 | 4e+03 | 0.312 | 0.0966 | 0.597 | 0.674 | 0.886 | yes |
| 0.1 | cal. | 0.1 | 0.0995 | -0.0005 | yes | 5.33e+03 | 1.21 | 4e+03 | 0.29 | 0.088 | 0.63 | 0.699 | 0.901 | yes |
| 0.5 | cal. | 0.5 | 0.484 | -0.0155 | yes | 3.91e+03 | 2.4 | 3.38e+03 | 0.306 | 0.115 | 0.865 | 0.964 | 0.898 | yes |
| 0.7 | cal. | 0.7 | 0.688 | -0.0122 | yes | 2.22e+03 | 3.46 | 2.4e+03 | 0.357 | 0.189 | 1.01 | 1.06 | 0.957 | yes |
| 0.8 | cal. | 0.8 | 0.778 | -0.0219 | NO | 1.71e+03 | 3.99 | 2.1e+03 | 0.413 | 0.238 | 1.08 | 1.11 | 0.975 | no |
| 0.9 | cal. | 0.9 | 0.865 | -0.0348 | NO | 1.38e+03 | 4.45 | 1.89e+03 | 0.47 | 0.289 | 1.12 | 1.15 | 0.968 | no |
| 0.95 | plain | 0.95 | 0.828 | -0.122 | NO | 1.52e+03 | 4.23 | 1.99e+03 | 0.439 | 0.264 | 1.09 | 1.13 | 0.961 | no |

Usable range per dimension (TraceLab, this split; one seed per point, so a single miss next to
hits is within sampling error):

| dimension | usable range | what ends it |
|---|---|---|
| duration, median | x1/64 to x64 (3 s to 4 h; base 218 s) | above x64 the calibrated target is missed by about 30% (few pilot sessions carry the weight) and ESS falls under 15% of the rows; below x1/64 the data end |
| duration, all deciles | x1/2 to x16 | nine constraints after blur: at x1/4 and x64 one decile is off by 17 to 23% |
| calls, median | x1/2 to x32 (7 to 480 calls; base 15) | below: the median is a small integer (3 asked as 3.75); above x32 ESS < 5% and the target is missed |
| calls, geometric mean | x1/8 to x32 | ESS: 193 at x32, with one session at 295 times the uniform weight |
| tool-wait median | x1/16 to x256 (9 ms to 37 s; base 0.145 s) | at x1024 ESS = 94 and the novelty ratio drops to 0.41 (near-copies of few donors) |
| compaction share | 1% to 97% (base 10.6%) | not reached in the sweep; ESS 691 at 97% |
| provider share | 0.5% to 99.5% | not reached; ESS never below a third of the rows |
| share with > 50 calls | 5% to 70% (base 22.5%) | the bootstrap carries sessions across the boundary: 80% gives 77.8%, 90% gives 86.5%, and at 2% and 95% no weights can make the realised share hit the target |

- **Novelty is not what limits a target.** The novelty ratio stays between 0.8 and 1.0 over the
  usable ranges (0.67 to 0.71 at the short-duration end, where sessions are single calls with few
  free coordinates) and collapses only together with the ESS (tool-wait x1024: 0.41). Tilted
  targets move the generated sessions and the reweighted held-out sessions into the same
  sparser regions: both nearest-row distances grow together (0.69 -> 1.26 against 0.78 -> 1.36
  for duration x1024).
- **Duplicate donors follow the ESS**: about 1 - (E / n)(1 - exp(-n / E)) for n draws at ESS E.
  At 1,000 draws: 8% unweighted, 13% at ESS 3,000, 21% at ESS 1,800, 36% at ESS 800, 55% at
  ESS 250. A duplicate donor is not a duplicate session (each draw is perturbed and realised
  afresh), but the scheduler should expect the request size to matter: ask for no more sessions
  than a few times the ESS.
- **The ESS floor of 2% of the rows** sits where the sweep stops being trustworthy: every point
  below it (duration x4096: 55; tool-wait x1024: 94) misses its target or loses novelty, and
  the points just above it (calls geometric mean x32: 193; duration x1024: 248) are already
  marginal.

## The tail cap under reweighting

SAMPLER_NOTES.md (open question 4) expected that a target moving mass into the tail would draw
mostly donors whose noise the cap has reduced, and return near-copies. Four tail targets, plain
weights, sampler with the cap (default) and without it; 20,000 sampled rows and one generation
run each:

| target | sampler | ESS | mean gain of drawn donors | donor mass with gain < 0.5 | mean calls, weighted real | mean calls, sampled | max calls, sampled | top-5% share, weighted real | top-5%, sampled | top-5%, generated | novelty (sampled) | novelty (generated) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (unweighted) | cap 1 (default) | 6.13e+03 | 0.859 | 0.0774 | 82 | 91.8 | 4.09e+04 | 0.605 | 0.617 | 0.676 | 0.878 | 0.828 |
| none (unweighted) | no cap | 6.13e+03 | 0.859 | 0.0774 | 82 | 126 | 3.38e+05 | 0.605 | 0.709 | 0.698 | 0.994 | 0.957 |
| duration median x16 | cap 1 (default) | 3.8e+03 | 0.867 | 0.0628 | 179 | 219 | 4.88e+04 | 0.504 | 0.555 | 0.525 | 0.886 | 0.921 |
| duration median x16 | no cap | 3.8e+03 | 0.867 | 0.0628 | 179 | 311 | 6.23e+05 | 0.504 | 0.679 | 0.562 | 1 | 1.04 |
| calls median x8 | cap 1 (default) | 2.58e+03 | 0.866 | 0.064 | 274 | 318 | 5.87e+04 | 0.428 | 0.468 | 0.434 | 0.88 | 0.862 |
| calls median x8 | no cap | 2.58e+03 | 0.866 | 0.064 | 274 | 437 | 7.37e+05 | 0.428 | 0.606 | 0.478 | 0.988 | 0.969 |
| calls geometric mean x4 | cap 1 (default) | 3.08e+03 | 0.86 | 0.0707 | 388 | 441 | 6.4e+04 | 0.57 | 0.585 | 0.535 | 0.927 | 0.936 |
| calls geometric mean x4 | no cap | 3.08e+03 | 0.86 | 0.0707 | 388 | 3.53e+03 | 4.17e+07 | 0.57 | 0.947 | 0.669 | 1.05 | 1.04 |
| share with calls > 500 = 0.5 | cap 1 (default) | 744 | 0.834 | 0.0853 | 688 | 798 | 4.71e+04 | 0.363 | 0.4 | 0.419 | 0.863 | 0.842 |
| share with calls > 500 = 0.5 | no cap | 744 | 0.834 | 0.0853 | 688 | 1.86e+04 | 3.41e+08 | 0.363 | 0.973 | 0.757 | 0.991 | 0.969 |

- **The cap does not concentrate on tail donors.** The mean noise factor of the drawn donors is
  0.86 unweighted and 0.83 to 0.87 under the tail targets; the mass on strongly capped donors
  (factor < 0.5) is 8% unweighted and 6 to 9% under the targets. The cap is relative to the
  neighbourhood radius inside a stratum, and isolated rows exist at every size.
- **No near-copies.** With the cap the novelty ratio is 0.86 to 0.93 on sampled rows and 0.84 to
  0.94 on generated sessions, the same as unweighted (0.88 / 0.83).
- **The cap matters more under tail targets, not less.** Without it the sampled maximum goes
  from 21,351 calls in the data to 3.4e5 unweighted and to 4.2e7 and 3.4e8 under the two
  heaviest targets, the mean number of calls is 1.6 to 27 times the weighted data, and the top-5%
  share of those two goes to 0.95 and 0.97. With the cap the maximum stays near 5e4 and the top-5% share is
  within 0.05 of the weighted data on sampled rows.
- **A residual inflation remains with the cap**: mean calls per session are 14 to 22% above the
  weighted data under the tail targets, against 12% unweighted, and the 99th percentile is up
  to 50% above (duration x16). Load computed from tail-heavy targets is biased upward by that
  much.
- **Far targets need calibration.** These runs use plain weights, and the blur grows with the
  distance (same runs, targeted statistic):

| target | sampler | target value | sampled rows | generated |
|---|---|---|---|---|
| duration median x16 | cap 1 (default) | 3.5e+03 | 2.03e+03 | 2.04e+03 |
| duration median x16 | no cap | 3.5e+03 | 2.05e+03 | 2.13e+03 |
| calls median x8 | cap 1 (default) | 120 | 79 | 69.5 |
| calls median x8 | no cap | 120 | 77 | 69 |
| calls geometric mean x4 | cap 1 (default) | 66.5 | 67 | 72.7 |
| calls geometric mean x4 | no cap | 66.5 | 67.8 | 72.7 |
| share with calls > 500 = 0.5 | cap 1 (default) | 0.5 | 0.403 | 0.393 |
| share with calls > 500 = 0.5 | no cap | 0.5 | 0.389 | 0.376 |

  The calibrated sweep above hits the same targets (duration x16: 3,140 s against 3,500; calls
  median x8: 121 against 120).

## Fan-out (Weka), feature rows only

`generate.py` does not attach fan-out yet (W4's model is not wired into `generate_sessions`),
so fan-out targets can only be checked on sampled feature rows. On the 393 Weka roots (44.5%
spawn subagents; sampler fitted on the roots' features):

| case | status | ESS | max weight / uniform | base | target | weighted real | sampled rows | duplicate donors at 200 draws | sampled rows inside the bucket |
|---|---|---|---|---|---|---|---|---|---|
| share(has_fanout) = 0.1 | ok | 265 | 1.62 | 0.445 | 0.1 | 0.1 | 0.0987 | 0.292 |  |
| share(has_fanout) = 0.25 | ok | 340 | 1.35 | 0.445 | 0.25 | 0.25 | 0.25 | 0.24 |  |
| share(has_fanout) = 0.75 | ok | 286 | 1.68 | 0.445 | 0.75 | 0.75 | 0.747 | 0.272 |  |
| share(has_fanout) = 0.9 | ok | 214 | 2.02 | 0.445 | 0.9 | 0.9 | 0.9 | 0.341 |  |
| share(has_fanout) = 0.98 | ok | 182 | 2.2 | 0.445 | 0.98 | 0.98 | 0.98 | 0.39 |  |
| median(children) x0.5 among spawning roots | ok | 143 | 3.93 | 4 | 2 | 2.71 | 3 | 0.439 | 1 |
| median(children) x2 among spawning roots | ok | 119 | 5.17 | 4 | 8 | 8.22 | 8 | 0.468 | 1 |
| median(children) x4 among spawning roots | ok | 79.9 | 8.54 | 4 | 16 | 16.3 | 11 | 0.52 | 1 |
| median(children) x8 among spawning roots | ess_collapse | 30.5 | 24.6 |  |  |  |  |  |  |
| share(max_live_children >= 3) = 0.6 among spawning roots | ok | 174 | 2.36 | 0.571 | 0.6 | 0.6 | 0.509 | 0.404 | 1 |
| cond: has_fanout | ok | 175 | 2.25 |  |  |  |  | 0.403 | 1 |
| cond: !has_fanout | ok | 218 | 1.8 |  |  |  |  | 0.345 | 1 |
| cond: children >= 10 | ess_collapse | 35 | 11.2 |  |  |  |  |  |  |

- The share of sessions that spawn can be set anywhere from 10% to 98% and is exact on sampled
  rows, because `children == 0` is inherited from the donor.
- The number of children among spawning roots can be moved by about x0.5 to x4 before the
  175 spawning roots run out (ESS 80 at x4, refused at x8). The quantile is blurred on a count
  this small (x4: 16 asked, 11 sampled); calibration on rows applies.
- TraceLab has no parent links, so on a TraceLab-fitted model `has_fanout` is undefined and any
  fan-out target or bucket is refused as outside the support. Steering fan-out on TraceLab-based
  sessions needs W4's cross-trace attachment first.

## What failed, was weakened, or is out of scope

- **Plain weights miss quantile and bucket targets** by up to 22% (medians) or 30% (tail
  deciles) on generated sessions. Use `calibrate=`; it is off by default only because the
  session-level pilot costs a minute per fitted model.
- **Exact minimum-KL calibration** (tilting along per-donor pilot averages) overfits pilot
  noise; replaced by the donor-tilt family (above). The calibrated weights are therefore not
  the minimum-KL weights for the realised population, only the member of the plain family that
  meets the constraints there.
- **Calibrated tolerance is loose** (0.018 in probability on the session pilot): enough for the
  0.15 / 0.02 acceptance tolerances, not for a tighter one. More pilot rows tighten it.
- **`cond` in donor mode leaks** on perturbed features (56% inside a duration bucket);
  `cond_mode="reject"` is needed for a strict bucket and is not the default.
- **Rejection truncates kernels at the bucket edge** instead of sampling the exact conditional
  law of the generator: mass that donors outside the bucket would send in is not added.
- **Burstiness, concurrency and start times** are not targets here (other team). **Per-call
  features** (prompt-length distribution, output length per call, prefix reuse per call) can be
  targeted only through session-level features (`first_prompt`, `new_tokens_med`,
  `out_tokens_med`, `cacheable_share`), since the reweighting acts on sessions.
- **Workload type** is supported as a label column (tested on a synthetic label); no real label
  exists in the features yet.
- **Not run:** Copilot-Azure; fan-out on generated sessions; a target evaluated through the
  full `evaluate.py` harness (Level 2 cache metrics under a target).
- **Thresholds chosen after seeing the data:** the ESS floor (2% of rows), the 0.15 / 0.02
  tolerances and the +-25% band were fixed after the first runs, not before.

## Changes to `generate.py`

- `Model` has a new field `features` (the training x_s rows in sampler order, set by `fit`).
- `generate_sessions` keeps its signature and gains keyword arguments `target=None`,
  `cond_mode="donor"`, `min_ess=None`, `calibrate=None`; `cond` no longer raises
  `NotImplementedError`. With none of them set the code path is the previous one. Sessions
  generated under a target or bucket record it in `provenance["target"]` / `["cond"]`.
- New function `pilot(model, level, k, seed, h, compaction)` (pilot rows for calibration, cached
  in `model.meta["pilot"]`).

## Open questions

1. Should `calibrate="rows"` be the default? It costs 0.5 s, fixes all four failures here, and
   only falls short where the call model is biased on the targeted feature.
2. The decile target after calibration has half the ESS of the plain one. A smooth
   distribution target (tilt along a spline of log x instead of nine steps) would blur less and
   need less correction; not built.
3. The expected-move comparison uses the real training rows. The generator's own distortion of
   each feature (table above: up to 0.14 dex on human pause) is common to both sides and
   cancels, but only to first order.
4. Targets are solved on one training set. Whether the same target gives the same population
   on another split or trace (a "long-session" workload on TraceLab against Copilot-Azure) is
   untested.
5. How should the scheduler's buckets be defined so that they are stable under the bootstrap?
   Buckets on inherited features (provider, compacted, has-fanout, labels) are exact; buckets on
   duration or calls need rejection, with acceptance 58% to 90%.
6. Under tail targets the mean number of calls per session is inflated by 14 to 22% over the
   weighted data even with the tail cap (unweighted: 12%). Is that acceptable for load
   generation, or should the cap be tightened for tail-heavy targets?
