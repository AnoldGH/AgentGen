# AgentGen — Mid-Semester Report: Code & Experiment Plan

Draft, 2026-11-01. Based on the design doc ("Design: ServeGen-Style Workload Generator for Agentic Serving", Oct 28) plus a read of ServeGen (paper + repo @ d70c8b2), the Copilot / Ant / TraceLab / AgentSysBench / XPerf papers, and the public trace files.

The report has three sections; every experiment below is **offline (CPU only)** unless marked GPU. GPU replay is a stretch goal for this report, not a dependency.

---

## 0. What the investigation changed relative to the design doc

| Design-doc assumption | What we found | Consequence |
|---|---|---|
| Archetypes can be parameterized from the Copilot paper (§3 table) | Copilot gives only archetype **shares + per-user medians** (Readers 41.7%, Coders 30.4%, Terminal 11.0%, Deep-loop 9.2%, Chat-only 7.6%; sessions/turns/tools-per-turn/tokens-per-turn medians). No per-archetype distributions, gaps, or cache data. | The doc's "fallback" becomes the **main path**: cluster archetypes from trace data; use Copilot shares/medians as *validation targets*. |
| Weka cc-traces give timing for concurrency/burstiness | Weka `t` is **relative to session start**; no shared wall clock; `hash_id_scope: "local"` (every session starts at hash 0). `in` = #blocks × 64, so it overstates input tokens. | Weka is good for **intra-session** prefix structure and subagent fan-out only. Cross-session concurrency/burstiness must come from TraceLab or the Copilot/Azure release. |
| ServeGen can be "run" on agentic data | ServeGen ships **no fitting code**, only Alibaba's pre-fitted clients. Its output is `(request_id, timestamp, input_tokens, output_tokens)`: no hash_ids, session, client, or dependency. Paper §7 explicitly scopes out prefix caching and tool calls. | We write `servegen_fit.py` (per-600 s window Gamma/Weibull + empirical length PMFs) and treat it as a *best-case* ServeGen. |
| TraceLab ≈ 4.3K sessions, 43 devs | v0.0.2 release: 665K rounds, 8,058 sessions, 52 users, **absolute ISO timestamps**, `prefix_tokens` / `newly_append_tokens`, per-tool latency. No hash_ids. | TraceLab is our primary agentic trace for timing, concurrency, archetype clustering, and held-out validation. |
| (not in doc) | Azure released a **GitHub Copilot Coding Agent 2026** trace (`AzurePublicDataset`, release `ghcp-coding-agent-2026`, ~3.2 GB, 301K sessions, 9.3M calls, per-call timestamps, prompt/completion/cached tokens). *Seen via release assets, schema not yet verified.* | If the schema holds up, this is the largest agentic trace with a real clock. Verify first (task D0). |
| (not in doc) | ServeGen's sampler reuses one uniform array for all fields in a window, so in/out lengths are perfectly rank-correlated (code reading; **not yet verified empirically**). | Cheap side finding for §2; verify before citing. |

---

## 1. Data inventory (what each section uses)

| Role | Dataset | Key fields we rely on |
|---|---|---|
| Agentic, intra-session prefix | **Weka CC 062126-256k** (HF `semianalysisai/cc-traces-weka-062126-256k`, 569 MB, 393 sessions, ~99K req) | `requests[].{t, in, out, hash_ids(64-tok), think_time, api_time, type, subagent}` |
| Agentic, timing/concurrency/clustering | **TraceLab v0.0.2** (`uw-syfi/TraceLab`, 101 MB gz) | `session_id, user, round_index, timing_events[].timestamp, prefix_tokens, newly_append_tokens, output_tokens, tools[]` |
| Agentic, scale (if verified) | **Copilot Coding Agent 2026** (Azure) | per-call timestamp, prompt/completion/cached tokens |
| Paired chat vs agent, same provider | **Bailian/Qwen** traceA (chat) vs coder / traceB (`alibaba-edu/qwen-bailian-usagetraces-anon`) | timestamp, lengths, `chat_id/parent_chat_id/turn`, hash_ids (16-tok; regroup ×4 → 64) |
| Paired chat vs agent, same cluster | **Mooncake FAST'25** `conversation_trace` vs `toolagent_trace` | timestamp(ms), lengths, hash_ids (512-tok, global) |
| Chat, timing at scale | **Azure LLM 2024 conv**, **BurstGPT v2** | timestamps, lengths (no sessions, no hashes) |
| Chat, multi-turn | **ServeGen `conversations_hashed.json`** (1,616 convs) | per-turn timestamps & counts |
| Published-only targets | Copilot, Ant, AgentSysBench numbers | transcribed into `data/published_targets.yaml` with paper §/Fig refs |

Note on block sizes: we normalize everything to **64-token blocks** where possible (Weka native; Bailian regroup 4×16). Mooncake stays at 512 and is reported separately.

---

## 2. Code layout

```
agentgen/
  schema.py            # pydantic/pyarrow: unified per-request table (below)
  ingest/              # one loader per source -> parquet in data/processed/
    weka.py tracelab.py copilot_azure.py bailian.py mooncake.py
    azure_llm.py burstgpt.py servegen_conv.py
  metrics/
    lengths.py         # in/out CDFs, ratio, context growth per step, lag-1 autocorr
    sessions.py        # req/session, steps/turn, gap decomposition (tool vs human)
    cachesim.py        # block-level prefix cache simulator (see below)
    concurrency.py     # active sessions(t), in-flight requests(t) under a service-time model
    arrivals.py        # per-window rate, CV, IDC, Gamma/Weibull fit (shared with servegen_fit)
    skew.py            # Lorenz curve, top-k% share
    compare.py         # KS / Wasserstein / relative error / DTW between two traces
  baselines/
    servegen_fit.py    # fit ServeGen ClientPool from a unified trace; generate via upstream ServeGen
    servegen_augment.py# charitable add-ons: pseudo-sessions + synthetic prefix chains
    naive.py           # i.i.d. session resampling + Poisson session arrivals
  gen/                 # AgentGen prototype (v0, enough for §3)
    archetypes.py      # clustering + per-archetype fitted distributions -> archetypes.yaml
    skeleton.py        # session -> turns -> steps -> gaps, context growth, compaction
    timeline.py        # client rate skew, renewal session arrivals, closed-loop intra-session
    writers.py         # Mooncake JSONL (v1); Weka JSON later
  sim/
    replay_offline.py  # discrete-event replay: closed-loop agent vs open-loop, toy server model
experiments/
  s1_chat_vs_agent.py  s2_servegen_gap.py  s3_design_ablation.py
  figs/  tables/
data/
  raw/ processed/ published_targets.yaml
third_party/ServeGen   # git submodule, pinned d70c8b2
```

**Unified schema (one row per LLM request):**
`source, client_id, session_id, parent_session_id, req_idx, turn_idx, kind {user, tool_result, subagent, compaction}, t_abs (nullable), t_rel, in_tokens, new_tokens, cached_tokens_reported (nullable), out_tokens, hash_ids (list, nullable), block_size, gap_before_s, tool_names, tool_latency_s, is_error`.

**Cache simulator (`cachesim.py`) is the core instrument for §1–§3.** Block-level, keyed by `(scope, hash_id)`. Modes: infinite / LRU-capacity (in blocks) / TTL. Outputs: overall token-weighted hit ratio, hit ratio by step position in turn, hit ratio vs preceding idle gap. For traces without hash_ids (TraceLab, Copilot-Azure), synthesize per-session prefix chains from `prefix_tokens`/`new_tokens`, as AIPerf's TraceLab loader does.
*Validation of the simulator itself:* with infinite cache + TTL sweep on TraceLab it should reproduce TraceLab's reported numbers (95.7% token-weighted; TTL 1 min ≈ 85%, 5 min ≈ 94%, 1 h ≈ 98.6%), and on Weka it should show the Copilot-style 2–10 min cliff. If it doesn't, we fix the simulator before using it as evidence.

---

## 3. Section 1: Agentic vs chatbot workloads (numeric analysis)

**Claim:** agentic and chat workloads differ in kind on several axes at once, not by a scale factor, so one generator family can't cover both.

Experiments (all `experiments/s1_chat_vs_agent.py`):

| # | Metric | Agentic sources | Chat sources | Expected contrast (lit.) |
|---|---|---|---|---|
| 1.1 | Input/output length CDF, in:out ratio | TraceLab, Weka, Bailian-coder | Azure-conv, BurstGPT, Bailian-A | ~68–126K in / ~200 out (≈300–500:1) vs ~750 / ~105 |
| 1.2 | Requests/session, steps/turn | TraceLab, Weka | Bailian-A, ServeGen-conv | median ~15 calls/session vs ~1–3.5 turns |
| 1.3 | Context growth: input[k+1] − input[k], lag-1 autocorr of input | TraceLab, Weka | Bailian-A | +~1.7K/step, 99% of steps grow; autocorr ≈ 1 vs low |
| 1.4 | Prefix hit ratio (cachesim, infinite & TTL), hit by step position | Weka, TraceLab, Bailian-coder, Mooncake-toolagent | Bailian-A, Mooncake-conv | ~96–98% vs (measure) |
| 1.5 | Intra-session gap distribution, split by kind | TraceLab (tool vs human), Weka | ServeGen-conv, Bailian-A | bimodal: sub-second/seconds (tool) + minutes (human) vs human-only ~100–300 s |
| 1.6 | Arrival burstiness: per-window CV, IDC; active sessions(t) | TraceLab, Copilot-Azure | Azure-conv, BurstGPT | measure (papers don't report CV, so this is new) |
| 1.7 | Token/cost composition: uncached prefill vs cached vs decode | TraceLab, Weka | Azure-conv, BurstGPT | prefix-dominated vs prompt+decode |
| 1.8 | Skew: Lorenz across sessions/users | TraceLab, Copilot-Azure | BurstGPT, Azure-conv | top 5% sessions ≈ 56% req (Ant) |

Deliverable: one summary table (agentic vs chat, median/P90 per metric, with source) + ~4 figures (1.1, 1.4, 1.5, 1.6). Every published number we quote goes into `published_targets.yaml` next to our measured value, so the two can be compared side by side.

Fairness note for the write-up: the cleanest pairs are *same-provider*: Bailian A vs coder and Mooncake conv vs toolagent. Lead with those; cross-dataset comparisons are supporting.

---

## 4. Section 2: ServeGen is insufficient for agentic workloads

**Claim:** even a *best-case* ServeGen fit (matched on rate(t), CV, and length marginals) fails on cache, dependency, and concurrency properties that drive serving decisions.

Steps (`experiments/s2_servegen_gap.py`):

1. **Fit.** Take TraceLab (and Copilot-Azure if available), with client = user. Per 600 s window: rate, CV, Gamma vs Weibull by KS (ServeGen's own procedure); per 6 h window: empirical in/out PMFs. Build a `ClientPool.from_clients(...)` and call upstream `generate_workload` for the same duration. Ablation: client = session, and a single aggregate client.
2. **Show the fit is fair.** Rate(t), window CV, and in/out marginals of the generated trace match the real trace (KS/Wasserstein). Without this, the comparison isn't convincing.
3. **Show what it misses.** Compare real vs ServeGen on:
   - prefix hit ratio (cachesim) under three charitable augmentations of ServeGen output: (a) unique blocks per request; (b) random pseudo-sessions with prefix chains (each request extends a random live chain); (c) ServeGen's multi-turn "conversation-aware" idea, grouping requests into conversations with ITT preserved;
   - hit ratio vs idle gap (Copilot cliff) and by step position;
   - lag-1 autocorrelation of input length within a session; in/out rank correlation (also tests the shared-uniform quirk);
   - active sessions(t) and in-flight requests(t);
   - **closed-loop sensitivity** (`sim/replay_offline.py`): slow the toy server by 2×. Real agent sessions stretch, because step k+1 waits for step k, while ServeGen's open-loop arrivals don't, so queue depth diverges. Simple service model: prefill time ∝ uncached tokens, decode ∝ output tokens.
4. **Optional GPU (if infra is ready):** replay real Weka/TraceLab vs ServeGen-fit through AIPerf on vLLM (Qwen3-0.6B/8B, prefix caching on). Compare `vllm:gpu_prefix_cache_hit_rate`, KV usage, TTFT. Design doc §6 step 4 is the smoke test.

Deliverable: a "matched vs not matched" table (✓ on rate/CV/lengths, ✗ on cache/dependency/concurrency) + 2–3 figures (hit ratio vs gap; active sessions(t); closed-loop slowdown).

---

## 5. Section 3: Early design experiments (what moves the fit closer)

**Claim:** each structural element of AgentGen measurably reduces fidelity error, and archetypes in particular matter.

**Setup.** Split TraceLab by user (e.g. 70/30). Fit on the train split, generate, and evaluate against the held-out split plus the published Copilot/Ant targets.

**Generator ladder** (each step adds one design element):

| ID | Generator | Adds |
|---|---|---|
| G0 | ServeGen-fit (from §2) | per-client arrivals + length marginals |
| G1 | NAIVE | i.i.d. session resampling + Poisson session arrivals |
| G2 | Skeleton, single population | sessions → turns → steps, fitted counts/gaps/context growth, closed-loop timing |
| G3 | G2 + archetypes | k-means / GMM on per-user (or per-session) features: tokens/turn, calls/turn, tools/turn, tool mix, turns/session |
| G4 | G3 + client rate skew | Pareto base rates, rate(t) |
| G5 | G4 + human idle gaps & compaction | turn-boundary idle distribution, compaction events |

**Fidelity metrics.** Wasserstein on per-request in/out/gap; cachesim hit ratio at TTL ∈ {1, 5, 10, 60 min} and the hit-vs-gap curve; DTW on active-sessions(t); top-5% share; hit by step position. These are scored against held-out TraceLab and against Copilot/Ant numbers *not used in fitting* (design doc E1).

**Archetype sub-study.**
- Pick k by silhouette/BIC.
- Map clusters to the Copilot archetypes by nearest medians.
- Report recovered shares vs Copilot's 41.7 / 30.4 / 11.0 / 9.2 / 7.6.

Caveat for the write-up: 52 developers is a small and biased population, so expect a mismatch here and report it honestly.

Deliverables:
- an error table (rows G0–G5, columns metrics);
- a "which component fixed which metric" summary;
- an archetype table with cluster medians next to Copilot's.

---

## 6. Order of work

| # | Task | Depends on | Section |
|---|---|---|---|
| D0 | Download + inspect raw files; verify Copilot-Azure schema & TraceLab license | — | all |
| D1 | `schema.py` + ingest Weka, TraceLab, Bailian, Azure-conv (then Mooncake, BurstGPT, ServeGen-conv, Copilot-Azure) | D0 | all |
| M1 | `cachesim.py` + validate against TraceLab/Copilot published numbers | D1 | 1,2,3 |
| M2 | lengths / sessions / arrivals / concurrency / skew metrics | D1 | 1 |
| S1 | Section 1 table + figures | M1, M2 | 1 |
| B1 | `servegen_fit.py` + fairness check | D1, M2 | 2 |
| B2 | augmentations + `replay_offline.py` closed-loop test | B1, M1 | 2 |
| G1 | NAIVE + skeleton (G1, G2) + Mooncake writer | D1 | 3 |
| G2 | archetype clustering (G3), skew/idle (G4–G5), ladder eval | G1, M1 | 3 |
| X  | (stretch) vLLM + AIPerf smoke test, Weka replay screenshot, one GPU comparison for §2 | infra | 2 |

Parallelizable across the 5-person split from the design doc: Data (D0–D1), Metrics/cachesim (M1–M2), ServeGen baseline (B1–B2), Generator (G1–G2), Infra (X). S1 starts as soon as M1/M2 land.

**If the report is due Nov 4 (design doc §8), minimum viable scope:**
- D1 for Weka, TraceLab and Bailian only
- M1 and M2
- S1
- B1 plus the cache/dependency/concurrency comparisons from B2 (skip the closed-loop test)
- G0–G3 only

Everything else becomes "in progress" in the report.

---

## 7. Open questions / risks

- **Deadline.** Is the mid-semester report the Nov 4 one? That decides full vs minimum scope.
- **Copilot-Azure trace.** We haven't verified its schema. If it has user IDs and timestamps, it beats TraceLab for §1.6/1.8 and for the §3 archetype study (301K sessions vs 8K).
- **TraceLab license.** The repo says Apache-2.0; AIPerf's docs say CC BY 4.0. Cite both and attribute either way.
- **Weka `in` overcount** (block-rounded). Use TraceLab or Copilot for exact length stats; use Weka only for prefix structure.
- **Ant's subagent figure.** It reports request-graph width 1 in 82.1% of sessions, i.e. width > 1 in ~17.9%. The design doc says 16.8%; recheck which number/definition we cite.
- **Copilot paper inconsistencies** (abstract vs Table 1 totals; prose vs table medians). Cite table values, with section refs.
- **Mid-semester GPU dependency.** Avoid it. All three sections stand on offline analysis plus the cache/replay simulator; GPU replay strengthens §2 if available.
