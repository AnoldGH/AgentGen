# Prefix-structure fill: findings (W5)

Code: `agentgen/sessions/fill.py`. Tests: `tests/sessions/test_fill.py` (16). Everything below is
produced by `python -m experiments.sessions.fill_validate --stage characterize|holdout|sweep|tracelab`
(about 10 + 40 + 6 + 8 min), which writes `out/fill/*.csv`, `characterization.yaml` and one log per
stage. Data: `data/processed/weka_full.parquet` (393 roots, 1,697 subagent sessions, 98,827 calls).

**Result in one paragraph.** A pure growing chain is wrong on real Weka sessions by 4.4 points of
hit ratio (unbounded: real 0.979, simulated 0.935; it triples the miss tokens), 3.6 points at TTL
5 min. The transplant brings this to 0.3 points on held-out roots (0.4 at root scope) and beats the
simulated chain on every Level 2 metric that depends on hash ids, by a factor of 6 to 17. It is
within the real-vs-real floor on 9 of the 11 metrics; on `hit_unbounded` and `hit_ttl60` it is not
(0.003 against a floor of 0.001 +- 0.001), because the population hit ratio of Weka is nearly
constant across splits. Most of the gain comes from the mechanism (typed, relative patterns), not
from the choice of partner: a RANDOM pool session already removes three quarters of the error
(0.010), the nearest ones another factor of 4. On TraceLab-shaped skeletons the matched and the
simulated chain are indistinguishable (0.978 vs. 0.981 unbounded): TraceLab sessions have almost
none of the deviations.

## 1. How Weka hash lists deviate from a growing chain

Method: for every call, the longest prefix shared with an earlier call of the same session
(`extract_patterns`). The lists form a trie: in all 89,389 calls with a shared prefix, one earlier
call has exactly that prefix as its own (0 violations), so "reference call + shared length" is a
lossless description of the prefix structure.

| Class of call (after the first) | main stream: calls / blocks | hit share | subagents: calls / blocks | hit share |
|---|---|---|---|---|
| grows from the previous call (the pure chain) | 89.6% / 92.2% | 0.993 | 73.9% / 89.8% | 0.977 |
| grows from an OLDER call (a side call or one-off prompt in between) | 1.7% / 1.3% | 0.982 | 9.3% / 6.8% | 0.958 |
| truncation: the prompt is a prefix of its reference | 1.7% / 1.7% | 1.000 | 0.0% | |
| partial: diverges inside the reference (edit of earlier context) | 5.0% / 4.6% | 0.937 | 1.5% / 1.7% | 0.699 |
| fresh: no shared prefix (side calls, one-off prompts, compaction) | 2.1% / 0.2% | 0 | 15.3% / 1.7% | 0 |

- Only 1.0% of root sessions and 51% of subagent sessions are pure chains.
- Side calls (prompt under 8K tokens): 1.8% of main-stream calls, 12.7% of subagent calls; nearly
  all share nothing (hit share 0.02-0.08). 74% of roots START with one (median first prompt 7 blocks). The main call
  after a side call still hits 87% of its prompt (it resumes the chain); the simulated chain gives
  it 4%.
- Partial divergence loses a median of 5 blocks (p75 9, p95 2,709): mostly an edit at the tail.
- Shrinks. 1,828 calls shrink by under 1% and still hit 98.9% (9.1M blocks). Deeper shrinks are a
  mixture: fresh in 30-67% of the cases, a retained prefix in the others (`out/fill/char_types.csv`).
- Parent and children. The first main prompt of a child shares a prefix with a SIBLING in 87% of
  the cases (median 465 blocks = 30K tokens, 92% of that prompt), with nothing in 10% (the first
  child of each root) and with the parent in 3% (median 47 blocks). Children do not inherit the
  parent's context. With one cache per root tree the hit ratio of subagent calls is 0.961 instead
  of 0.939 (all calls: 0.983 vs. 0.979).
- Session start: nothing is shared across roots in the release (ids are per root), so a common
  system prompt across sessions cannot be measured; it is an option of `fill`, off by default.

**How wrong the pure growing chain is** (all of Weka, same sizes and clock, `phi` + `cachesim`):

| Metric | real | simulated chain | error |
|---|---|---|---|
| hit unbounded | 0.979 | 0.935 | 0.044 |
| hit TTL 1 / 5 / 10 / 60 min | 0.840 / 0.939 / 0.951 / 0.972 | 0.817 / 0.903 / 0.913 / 0.929 | 0.023 / 0.036 / 0.038 / 0.043 |
| hit LRU (canonical schedule) | 0.486 | 0.457 | 0.029 |
| hit by call position (MAE) | | | 0.050 |
| hit vs. idle gap (MAE) | | | 0.073 (gap under 1 s: 0.89 real, 0.65 simulated) |
| cacheable share per session (W1) | | | 0.099 |
| KV footprint (kv_ttl5, kv_session) | | | 0 by construction: `phi` computes them from sizes, not ids |

The simulated chain is too PESSIMISTIC. Where its 4.4 points go (real minus simulated hits, % of all
blocks, by call type): tiny shrinks 2.65, main call after a side call 1.15, chain resuming after a
one-off prompt 0.51, dips 0.16, drops 0.15. So it is not compaction that it gets wrong but (a) "a
prompt that shrank shares nothing" and (b) "the reference is always the previous call".

## 2. API

```python
pool = build_pool(weka_df)                       # Pool of PoolEntry: n, ref, shared (+ xkind, xshared), no ids
pool_id, dist = match(skeleton, pool, rng, k=5)  # uniform among the k nearest of the same kind
filled = fill(skeleton, pool, rng)               # one session
filled = fill_tree(root, children, pool, rng, namespace=1)
filled = fill_sessions(sessions, pool, rng)      # groups by parent_id, one namespace per root
FillConfig(k=5, max_distance=3.0, max_stretch=8.0, min_stretch=1/16, align="type",
           stretch_mode="once", shared_prefix_tokens=0, shared_child_prefix_tokens=0, force=None, partners=None)
```

Inputs are not modified. `len(hash_ids) == ceil(in_tokens / 64)` always. Ids are
`(namespace << 32) | counter`; namespace 0 holds the optional shared prefixes. `provenance` gets
`fill`, `fill_reason` (ok / distance / stretch / empty_pool / forced), `pool_id`, `distance`,
`stretch`, `fill_default_calls`, `namespace`. Building the pool takes 15 s; filling 30K calls 3 s.

**Matching.** Roots among pool roots, children among pool children. Features: log10(1 + x) of
calls, median new tokens per call (from sizes: growth, or the whole prompt after a shrink), median
prompt, duration; linear: share of side calls, share of shrinking main calls, has subagents (roots).
Each is z-scored with the pool mean and sd of its kind; distance = root mean square of the z
differences over the usable features. Sampling uniformly among the 5 nearest: on held-out Weka the
most used pool session serves 4-16 sessions (k = 1: 5-48), at a cost of 0.0004 on `hit_unbounded`.

## 3. Alignment rule

1. Type every call from sizes only (both sides): SIDE (under 8K tokens and under a quarter of the
   session's largest prompt); the others are main calls, typed against the previous main call:
   FIRST, GROW, TRIM (smaller by under 1%), DIP (smaller, at least half), DROP (under half),
   RESUME (back at or above the largest prompt so far after a main call under 90% of it).
2. Skeleton call k takes the pattern of the pool call of the SAME type nearest in relative position
   ((k + 0.5) / K vs. (j + 0.5) / J).
3. The pattern is applied relatively: the reference is "the lag-th previous main (or side) call" or
   "the largest main call so far"; the shared length is the whole reference when the pool call kept
   its whole reference (or was a prefix of it), else the same fraction of the reference; capped by
   the call's own size. New blocks are fresh ids.
4. Stretch (K > J): when a pool GROW call serves several skeleton calls, only the nearest copy
   takes its pattern, the others extend the chain with fresh blocks. Truncation (K < J): pool calls
   are skipped.
5. Children: a prefix shared with a sibling is transplanted as a fraction of the child's prompt,
   onto the latest main call of another child of the same root; with the parent, as an absolute
   number of blocks. A pool child that had no sibling yet, given to a later-born child, uses the
   pool median (0.92).
6. A type the pool session lacks falls back to a fixed rule for that call (1.3% of calls).

Ablation `align="position"` (same relative position whatever the type, same lag in calls): 0.030
error on `hit_unbounded`, barely better than the simulated chain. The types carry the result.

## 4. Held-out evaluation and thresholds

Protocol: roots split 70/30 (children follow), 3 splits x 2 seeds; pool from the training roots;
held-out sessions stripped of ids, filled, scored against their true ids (`phi.compare_summaries`,
engine cachesim, same clock). `floor` = training sessions vs. held-out sessions. Mean error:

| Metric | floor (sd) | **matched** | random partner | position align | simulated | sim_side | matched within floor |
|---|---|---|---|---|---|---|---|
| hit_unbounded | 0.0010 (0.0006) | **0.0027** | 0.0103 | 0.0298 | 0.0448 | 0.0324 | no |
| hit_ttl60 | 0.0014 (0.0006) | **0.0033** | 0.0104 | 0.0307 | 0.0439 | 0.0315 | no |
| hit_ttl10 | 0.0077 (0.0022) | **0.0033** | 0.0092 | 0.0308 | 0.0397 | 0.0276 | yes |
| hit_ttl5 | 0.0099 (0.0007) | **0.0030** | 0.0082 | 0.0305 | 0.0370 | 0.0250 | yes |
| hit_ttl1 | 0.0544 (0.0281) | **0.0021** | 0.0043 | 0.0280 | 0.0236 | 0.0124 | yes |
| hit_lru | 0.1503 (0.0507) | **0.0063** | 0.0091 | 0.0339 | 0.0395 | 0.0305 | yes |
| hit_by_pos | 0.0185 (0.0013) | **0.0059** | 0.0098 | 0.0754 | 0.0543 | 0.0179 | yes |
| hit_vs_gap | 0.0066 (0.0032) | **0.0032** | 0.0113 | 0.0463 | 0.0708 | 0.0396 | yes |
| f_cacheable_share (W1) | 0.0356 (0.0097) | **0.0054** | 0.0087 | 0.1103 | 0.1058 | 0.0321 | yes |
| kv_ttl5, kv_session | 0.11, 0.25 | 0 | 0 | 0 | 0 | 0 | trivially |
| root scope: unbounded | 0.0010 (0.0013) | **0.0041** | 0.0118 | 0.0308 | 0.0489 | 0.0364 | no |
| root scope: TTL 5 | 0.0108 (0.0024) | **0.0043** | 0.0096 | 0.0315 | 0.0405 | 0.0286 | yes |
| root scope: unbounded, subagent calls | 0.0121 (0.0151) | **0.0112** | 0.0118 | 0.0796 | 0.0752 | 0.0361 | yes |
| paired: per-session cacheable share, MAE | | **0.014** | 0.015 | 0.116 | 0.107 | 0.034 | |
| paired: abs. hit-token error / all tokens | | **0.0053** | 0.0128 | 0.0306 | 0.0452 | 0.0334 | |

Levels (unbounded): true 0.9785, matched 0.9757, random 0.9682, simulated 0.9337. sd of the matched
errors over splits x seeds is 0.001 or less, so matched < random < simulated is not noise.
`sim_side` is a hand rule without a pool (side calls fresh, main calls keep the previous MAIN
prompt when they grow): it recovers a quarter of the gap. With the default thresholds no held-out
session falls back (distance p99 1.07, stretch p1-p99 0.40-2.19), so `default` = `matched`.

**Acceptance.** Better than the simulated chain on every metric that step 1 showed to be wrong:
yes, by 6x to 17x. Within the floor: 9 of 11 `phi` Level 2 metrics; NOT on `hit_unbounded` and
`hit_ttl60` (and root-scope unbounded), where the remaining bias of -0.3 points exceeds a floor of
0.1 point. The floor on the others is loose because train and held-out sessions differ in sizes and
gaps while a fill is scored on the same skeletons.

**Degradation and thresholds** (`--stage sweep`, split 0, partner imposed; abs. hit-token error of
root sessions, matched vs. simulated; children show no degradation anywhere):

| Imposed stretch K / J | 1/16 | 1/8 | 1/4 | 1/2 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| matched | 0.007 | 0.006 | 0.005 | 0.004 | 0.003 | 0.005 | 0.009 | 0.012 | 0.027 |
| matched, `stretch_mode="replicate"` | | | | | | 0.006 | 0.013 | 0.017 | 0.056 |
| simulated | 0.067 | 0.054 | 0.051 | 0.042 | 0.042 | 0.042 | 0.042 | 0.042 | 0.041 |
| sessions where matched is worse | 7% | 9% | 9% | 14% | 14% | 20% | 26% | 30% | 43% |

| Match distance | <0.25 | 0.25-0.5 | 0.5-0.75 | 0.75-1 | 1-1.5 | 1.5-2 | 2-3 | >3 (n = 3) |
|---|---|---|---|---|---|---|---|---|
| matched | 0.003 | 0.006 | 0.008 | 0.007 | 0.011 | 0.012 | 0.008 | 0.005 |
| simulated | 0.034 | 0.043 | 0.043 | 0.035 | 0.056 | 0.043 | 0.026 | 0.221 |

- Truncating a long pattern is harmless down to 1/16. Stretching degrades steadily; at 16 the
  per-session error (0.056) reaches the simulated chain's (0.066) and 43% of sessions are worse.
  `max_stretch = 8`, `min_stretch = 1/16` (nothing tested beyond).
- Distance degrades slowly (rank 1 to rank 250 neighbour: 0.004 to 0.013) and the matched fill wins
  in every bin up to 3; beyond there are 3 sessions. `max_distance = 3.0` is the limit of the
  evidence, not a measured break-even point.
- Repeating the pattern on every copy of a stretched call doubles the error at stretch 16: hence
  `stretch_mode="once"`.

## 5. TraceLab-shaped skeletons

All 8,058 TraceLab sessions with sizes, gaps and latencies only (new tokens recomputed from sizes,
`cached_tokens_reported` withheld), filled from the full Weka pool. 7,529 sessions (85% of calls)
are matched, 505 fall back on stretch (TraceLab sessions with many times more calls than their
partner; up to 21K calls against 2,977 in the pool) and 24 on distance. Median distance 0.62,
median stretch 0.60. Token-weighted hit ratio, session-scope cache:

| | fill (default) | simulated (logical) | reported by the provider |
|---|---|---|---|
| unbounded | 0.978 | 0.981 | |
| TTL 60 min | 0.972 | 0.975 | |
| TTL 5 min | 0.931 | 0.934 | 0.956 |
| MAE vs. reported by position in turn (TTL 5 / TTL 60) | 0.017 / 0.013 | 0.015 / 0.016 | |
| MAE vs. reported by idle gap (TTL 5 / TTL 60) | 0.140 / 0.092 | 0.140 / 0.094 | |

By idle gap, reported vs. fill at TTL 60: <1 s 0.982 / 0.977; 1-30 s 0.982 / 0.987; 30 s-2 min
0.969 / 0.973; 2-10 min 0.852 / 0.979; 10 min-1 h 0.615 / 0.956; >1 h 0.069 / 0. First call of a
turn: reported 0.832, fill 0.697 (TTL 5) or 0.923 (TTL 60).

- Matched and simulated agree within 0.3 points everywhere: TraceLab sessions contain very few
  side calls or tiny shrinks, so the pattern of the partner changes little. The fill is slightly
  lower because Weka patterns bring deviations TraceLab may not have.
- Below 2 min of idle gap the filled chains are within 0.5 points of the reported hit ratio. Above
  it, no single TTL reproduces the provider (0.85 at 2-10 min, 0.61 at 10 min-1 h: a mixture of
  5-min and 1-h retention). That is a property of the cache policy, not of the prefix structure.
- This comparison cannot validate the transplant on TraceLab: the reported reads confound prefix
  structure with the provider's eviction.

## 6. What failed or was weakened

- First version (types SIDE/FIRST/GROW/DIP/DROP, side = under a quarter of the session MEDIAN
  prompt): subagent sessions that are mostly side calls were mistyped; error 0.008 on
  `hit_unbounded`, no better than the hand rule on children. RESUME, TRIM and the high-water
  reference were added after looking at the held-out errors of split 0; splits 1 and 2 improved by
  the same amount, but the type definitions were tuned on data that is also scored.
- Not within the floor on `hit_unbounded` / `hit_ttl60` (see section 4).
- The "simulated" baseline is the frozen rule with Weka's sizes, where a shrinking prompt shares
  nothing because `new_tokens` is unknown. A skeleton whose `new_tokens` are well modelled at
  shrinks would make the simulated chain less wrong than here.
- KV footprint cannot judge a fill: `phi` derives it from sizes.
- Per-session accuracy is modest: the paired MAE of the cacheable share is 0.014 and the matched
  fill is worse than the simulated chain for 14% of roots at stretch 1.

## 7. Requested changes (files I may not edit) and open questions

- `phi`: Level 2 uses `scope="session"`, which cannot see prefixes shared between siblings (2.2% of
  subagent blocks). Add root-scope hit ratios (here: `fill_validate.root_scope`).
- `phi`: `kv_ttl5` / `kv_session` ignore hash ids; a resident-block version would need the ids.
- `evaluate.py` splits by `client_id` and loads TraceLab; Weka needs the root split of
  `fill_validate.split_roots`.
- `types.py` says ids are "session-local"; `fill` numbers them per root tree (`namespace << 32`).
- Should the generator emit side calls and tiny shrinks at Weka's rates? If W3 skeletons have none,
  the matched path changes little (as on TraceLab) and the fill cannot add them: it never changes
  sizes.
- Is the subagent system prompt shared ACROSS roots? Weka cannot tell; `shared_child_prefix_tokens`
  (30K tokens would match the sibling share) and `shared_prefix_tokens` are untested guesses.
- The pool has roots of 20+ calls only; shorter generated sessions are truncations of longer
  patterns (fine down to 1/16 in the sweep, which used Weka sizes).
