"""Section 1 driver: ``python -m experiments.s1.make_all`` (from repo root).

Runs experiments 1.1-1.8 on every source present in data/processed/, writes
report/figs/s1_*.pdf, report/tables/s1_{measured,numbers,vs_published}.tex and
experiments/s1/out/s1_measured.json.  Missing sources are skipped (listed in
the JSON notes); a failing experiment is logged and the rest still run.

Options:
  --data-dir DIR   read parquet files from DIR instead of data/processed
  --only a,b       restrict to experiment groups: structure,cache,timing,skew
Env: S1_MAX_SESSIONS / S1_MAX_REQS bound the cache-simulation sample.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import agentgen  # noqa: F401  (sets MKL_THREADING_LAYER before numpy work)

from . import cache, common, figs, skew, structure, tables, timing

GROUPS = {"structure": structure.run, "cache": cache.run, "timing": timing.run, "skew": skew.run}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--only", default=",".join(GROUPS))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    res = common.Results()
    prev = common.OUT_DIR / "s1_measured.json"
    if a.only != ",".join(GROUPS) and prev.exists():  # partial run: keep other groups' values
        import json
        old = json.loads(prev.read_text())
        for m, d in old["values"].items():
            for src, v in d.items():
                res.put(m, src, float("nan") if v is None else v)
        res.notes = [n for n in old["notes"] if not any(n.startswith(f"[{x}") for x in ("1.",))]
    present = common.available(a.data_dir)
    missing = [k for k in common.ORDER if k not in present]
    common.log.info("sources present: %s", list(present))
    if missing:
        res.note("missing sources: " + ", ".join(missing))
    for g in [x for x in a.only.split(",") if x]:  # "--only ," regenerates tables from the saved JSON
        t0 = time.time()
        common.guarded(g, GROUPS[g], res, data_dir=a.data_dir, res=res)
        common.clear_cache()
        common.log.info("[%s] %.1fs", g, time.time() - t0)
    common.guarded("figs", figs.make, res=res)
    common.guarded("tables", tables.write_all, res, list(present), res=res)
    res.dump(common.OUT_DIR / "s1_measured.json")
    common.log.info("done; %d notes", len(res.notes))
    return res


if __name__ == "__main__":
    main()
