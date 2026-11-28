# Shared contract for all agents (read before writing code)

Root: `F:\Git Projects\AgentGen` (Git Bash: `/f/Git Projects/AgentGen`). Python: anaconda `python` 3.11 (pandas 2.1, pyarrow 14, scipy 1.16, sklearn 1.2, matplotlib). TeX Live 2025 (`latexmk -pdf`).

## Ownership (do not edit files you don't own; ask the orchestrator instead)
| Path | Owner |
|---|---|
| `agentgen/ingest/`, `agentgen/schema.py`, `agentgen/cachesim.py`, `agentgen/metrics/`, `data/` | Core agent |
| `experiments/s1/`, `report/sections/s1_*.tex`, `report/figs/s1_*`, `report/tables/s1_*` | Section 1 agent |
| `experiments/s2/`, `report/sections/s2_*.tex`, `report/figs/s2_*`, `report/tables/s2_*`, `third_party/ServeGen` | Section 2 agent |
| `experiments/s3/`, `agentgen/gen/`, `report/sections/s3_*.tex`, `report/figs/s3_*`, `report/tables/s3_*` | Section 3 agent |
| `report/main.tex`, `report/refs.bib`, `PLAN.md`, `CONTRACT.md` | Orchestrator (section agents append bib entries to `report/refs_<sN>.bib`) |

Section agents may add helper code inside their own `experiments/sN/` dir. If they need a change in core code, write the request to `experiments/sN/CORE_REQUESTS.md`.

## Data
- Raw downloads: `data/raw/<source>/`. Processed: `data/processed/<source>.parquet`.
- Status of every source: `data/processed/STATUS.md` (written by the core agent; lists rows, sessions, caveats).

## Unified per-request schema (`agentgen/schema.py`)
One row per LLM request:
`source, client_id, session_id, parent_session_id, req_idx, turn_idx, kind {user, tool_result, subagent, compaction, unknown}, t_abs (float s, nullable; epoch or trace-relative but shared across sessions), t_rel (s since session start), in_tokens, new_tokens, cached_tokens_reported (nullable), out_tokens, hash_ids (list[int], nullable), block_size (int, nullable), gap_before_s, tool_names (list[str], nullable), tool_latency_s (nullable), is_error (nullable)`.
Missing information is null, never fabricated. Each loader's docstring documents how every column was derived.

## Cache simulator (`agentgen/cachesim.py`)
`simulate(df, mode="infinite"|"lru"|"ttl", capacity_blocks=None, ttl_s=None, scope="session"|"global", block_size=64) -> per-request DataFrame [hit_blocks, total_blocks, hit_tokens]` plus helper summaries (token-weighted hit ratio, by step position in turn, vs preceding idle gap). For rows without hash_ids, `synthesize_hash_ids(df)` builds per-session prefix chains from in_tokens/new_tokens/cached tokens and documents its assumption.

## Report
- `report/main.tex` `\input`s `sections/s1_*.tex`, `s2_*.tex`, `s3_*.tex`. Each section file must compile standalone-inside-main (no preamble). Packages available in main: amsmath, booktabs, graphicx, siunitx, hyperref, xcolor, subcaption, multirow, natbib.
- Figures: PDF, saved by scripts under `experiments/sN/`, so every figure is regenerable from one command (`python -m experiments.sN.make_all` or similar).
- Every number in the text is either computed by our scripts (cite the script) or quoted from a paper (cite with section/figure). Mark assumptions explicitly.

## Environment gotcha (found by S1 agent)
Anaconda here lacks `libiomp5md.dll`; the first numpy BLAS call crashes. Set `MKL_THREADING_LAYER=SEQUENTIAL` (env var, before importing numpy) in every entry point, e.g. at the top of your package `__init__.py` via `os.environ.setdefault(...)`.
Bibliography: `main.tex` uses `\bibliography{refs,refs_s1,refs_s2,refs_s3}`; prefix your bib keys with `s1-`/`s2-`/`s3-`.
