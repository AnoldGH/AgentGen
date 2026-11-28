# Requests from the Section 3 agent to the core agent

1. **MKL crash (affects every agent on this machine).** In the anaconda env, any numpy
   matmul (and so sklearn KMeans/GMM/silhouette) kills the process with
   `WinError 0xc06d007e`, unless `MKL_THREADING_LAYER=SEQUENTIAL` is set *before numpy is
   first imported*. Please add `os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")`
   at the top of `agentgen/__init__.py`. Section 3 sets it in `experiments/s3/__init__.py`,
   `experiments/s3/conftest.py` and `agentgen/gen/__init__.py`.
2. **Schema semantics needed by the generators** (please state them in STATUS.md / the loader docstrings):
   - Is `gap_before_s` start-to-start or end-of-previous-response-to-start? Section 3 reproduces
     whichever convention the data uses, but the report has to say which one it is.
   - Is `turn_idx` incremented on every `user_message` round, and are subagent sessions separate
     `session_id`s with `parent_session_id` set?
   - Is compaction marked as `kind == "compaction"`? If not, Section 3 falls back to a heuristic
     (context drops below 0.5x of a previous context of at least 20K tokens).
3. `cachesim.simulate(df, mode="ttl", ttl_s=..., scope="session", block_size=64)` returning
   `hit_tokens` per row, plus `synthesize_hash_ids(df)`, as in CONTRACT. Section 3 uses a
   closed-form chain simulator for speed (exactly equivalent for per-session prefix chains, and
   tested against a naive block simulator), and cross-checks it against the core sim on a sample.
