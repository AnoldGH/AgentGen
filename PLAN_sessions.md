# Synthetic sessions: plan for our half

Written 2026-11-28. Final report due Dec 18. Supersedes §5 of `PLAN.md` for the session generator; the arrival/scheduling half is owned by the other team.

## 1. Scope

**Ours:** produce synthetic agentic sessions that are new but statistically indistinguishable from real ones.
1. Generate a session *skeleton* from patterns learnt from real traces.
2. Give it prefix (KV-cache) structure: reuse the closest real trajectory, or simulate a chain when no close match exists.

**Not ours:** when sessions start, client rates, aggregate burstiness and concurrency. `agentgen/gen/timeline.py` and `naive.py` move to the arrival team.

**Interface between the halves** (first deliverable, goes into `CONTRACT.md`):

```
generate_sessions(n, cond=None, seed) -> list[Session]
Session: id, parent_id, features x_s, calls[]
Call:    gap_before_s (end-to-start, closed-loop), kind {user, tool_result, subagent},
         in_tokens, new_tokens, out_tokens, hash_ids, spawn -> child Session ids
```

Sessions carry relative timing only; the scheduler assigns absolute start times. `cond` lets the scheduler request sessions by Φ bucket (duration, fanout, tool-wait profile, workload type).

## 2. Data

| Trace | Role | Why |
|---|---|---|
| TraceLab v0.0.2 (8,058 sessions, 52 developers) | Fit skeleton: counts, gaps, tools, context growth, compaction | Per-event timestamps, per-call prefix/new tokens, tool latency and errors |
| Weka CC 062126, **full** release (393 roots + subagents) | Trajectory pool; only source for fanout | Real 64-token hash IDs, parent-child links |
| Copilot-Azure 2026 (272K sessions) | Out-of-population validation; session-level workload types | Scale; reported cached tokens. No tools, no user IDs, completion timestamps |

Chat traces are a negative control only. To do: re-ingest the full Weka release (we processed the 256K-capped variant, which drops heavy requests).

## 3. Φ as a measurement function

One module, `agentgen/phi.py`, computes Φ on any set of sessions, real or synthetic. Fitting and evaluation both call it.

Per-session feature vector x_s:
`turns, calls, duration, median new tokens/call, first-prompt size, output/call, tool-wait median, human-pause median, tool mix, compaction count, children, max simultaneous children, cacheable share`

## 4. Generator pipeline

1. **Sample x_s by smoothed bootstrap.** Draw a real training row; add noise in log-feature space with covariance taken from its k nearest neighbours; round counts. Bandwidth h chosen by held-out likelihood. h = 0 is replay; large h degenerates to independent marginals.
2. **Apply the target Φ by reweighting rows** (raking / importance resampling) before step 1, never by editing a session internally. Targets outside the pool's support are flagged.
3. **Generate the call sequence given x_s:**
   - new tokens per call, by trigger (tool result vs. user message);
   - gaps: tool latency by tool category, human pause separately;
   - compaction as a hazard in context utilization (calibrate to ~7-8% of sessions, ~70% prompt drop);
   - fanout: spawn probability per call, children per spawn, child offset and length, fitted on Weka in 2-3 buckets of the shared features.
4. **Prefix structure.**
   - Match the skeleton to the nearest pool trajectory on (calls, median new tokens/call, tool mix, has subagent, duration).
   - Copy its hash chain; stretch by appending synthesized blocks, or truncate, to fit the skeleton.
   - If match distance or stretch factor exceeds a threshold, fall back to a fully simulated chain (today's `iter_prefix_chains`).
   - Renumber hashes per session; shared prefixes across sessions only on request.
5. **Emit** in the unified schema, Mooncake JSONL, and a new Weka-format writer (closed-loop delays, SPAWN/JOIN).

## 5. Evaluation

**Setup.** Split TraceLab by developer 70/30, 3 splits x 2 seeds. Every metric is reported against three anchors: the *floor* (real vs. real), *replay* of training sessions, and the *bad anchor* (i.i.d. per-request / ServeGen fit).

**Decision rule.** Good = within one split/seed sd of the floor. Bad = no better than the bad anchor. A change is an improvement only if it lowers its target metric by more than one sd and worsens no other metric by more than one sd. The full metric vector is always reported; no blended score.

**Level 1, session fidelity** (Wasserstein distance or absolute error):
- structure: turns, calls/turn, calls/session, duration
- per call: prompt length, new tokens, output length
- context growth: lag-1 correlation of prompts; compaction share and drop
- gaps: tool wait, human pause
- fanout: share of sessions that spawn, children, simultaneous children
- joint: distance on (turns, calls, tokens/turn); top-5% session share

**Level 2, cache behaviour** (same simulator, same settings for real and synthetic):
- hit ratio under unbounded, LRU, and TTL 1/5/10/60 min
- hit by call position; hit vs. preceding idle gap
- KV footprint (resident blocks x time)
- decisive comparison is against Weka's real hashes and reported cached tokens, to avoid scoring synthesized chains against chains derived from the same numbers

**Level 3, serving** (GPU): replay real and synthetic sessions under the *same* start schedule on vLLM via AIPerf; compare prefix hit rate, KV occupancy, TTFT/TBT; then check whether a KV-retention sweep picks the same setting.

**Standing checks:**
- *Round trip:* Φ(generate(Φ(train))) matches Φ(held-out) within the floor.
- *Control:* moving one target dimension moves that dimension and leaves the others within noise.
- *Novelty:* distance from each synthetic session to its nearest training session, compared with the same for held-out real sessions. Much closer = memorizing; much farther = implausible.
- *Generalization:* fit on TraceLab, score on Copilot-Azure and Weka, and against unfitted published numbers (Copilot paper hit-by-position 45/86/92-94%, compaction 7.8% of sessions; Ant top-5% share 56%).

## 6. Work items

| # | Item | Acceptance test | Target |
|---|---|---|---|
| W0 | Commit current tree; `Session` contract in `CONTRACT.md`; hand `timeline.py` to arrival team | Other team can generate against a stub | Nov 30 |
| W1 | `phi.py`: feature vector + Level 1/2 metrics + anchors, refactored from `experiments/s3` | Reproduces the mid-report ladder numbers | Dec 2 |
| W2 | Smoothed bootstrap for x_s, bandwidth selection, novelty check | Joint metric and top-5% share within floor; novelty distance ~ held-out | Dec 4 |
| W3 | Call-sequence models conditioned on x_s; compaction hazard | Prompt-length W1 <= replay + 1 sd; compaction share 7-8% | Dec 6 |
| W4 | Re-ingest full Weka; fanout model | Fanout metrics within floor on held-out Weka roots | Dec 8 |
| W5 | Trajectory fill with stretch/truncate and fallback | Level 2 within floor against Weka hashes; matched vs. simulated reported side by side | Dec 10 |
| W6 | Target-Φ reweighting | Control check passes on duration, fanout, tool-wait | Dec 12 |
| W7 | Weka-format writer; AIPerf loads it; vLLM smoke test; Level 3 | Real vs. synthetic server-side hit rate within run-to-run noise | Dec 14 |
| W8 | Results and writing | | Dec 18 |

W2-W4 are independent after W1 and can run in parallel. W7 depends on GPU access, which we have not confirmed; if it slips, Levels 1-2 carry the report.

## 7. Assumptions and risks

- **Fanout is attached across traces.** Weka fanout is conditioned only on features it shares with TraceLab. This cannot be tested with current data; stated as an assumption.
- **Small fanout sample.** 175 Weka sessions have subagents; fits stay coarse.
- **TraceLab is 52 developers from one group.** Copilot-Azure is the check, but it lacks tools and start times.
- **Perturbation costs fidelity.** Replay is at the floor; the bootstrap can only match it. The bandwidth dial and the novelty check make the trade explicit.
- **Stretching trajectories.** A perturbed skeleton has no exact pool partner; the stretch threshold needs tuning and its effect on Level 2 must be reported.
- **Workload types are demoted** to a conditioning label, fitted on Copilot-Azure sessions; revisited only after W2-W5 pass.
