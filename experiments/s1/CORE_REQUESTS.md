# Section 1 -> Core requests

The core agent answered all of the original requests in `data/processed/STATUS.md` ("Answers to experiments/s1/CORE_REQUESTS.md"). S1 now:

- uses `agentgen.cachesim` directly;
- uses the parquet stems listed in STATUS.md;
- treats `gap_before_s` as end-to-start idle time, and uses start-to-start diffs for sources where it is null.

Nothing is open.
