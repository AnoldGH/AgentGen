"""Experiment A unit: policy sweep of four workloads on one split of one trace.

    python -m experiments.sessions.decision.exp_a --source tracelab --split 0 [--quick] [--force]
    sources: tracelab | copilot_azure_sample | weka_full
    --max-roots N   subsample N root sessions of the trace before splitting (seeded, the same for
                    every unit). Default: all (Weka: 393 roots -> 118 held-out trees per unit).

One unit = one (source, split); result ``<out>/exp_a/<source>/split_<i>.parquet`` (long table of
``core.to_long`` plus unit timing and peak memory). The unit skips itself when the file exists.

Workloads (same number of root sessions; split of ``experiments.sessions.evaluate``: TraceLab by
developer, Copilot-Azure by session, Weka by root; 70/30):
  truth   held-out real sessions
  replay  training sessions resampled with replacement (``phi.anchor_replay``)
  ours    generator fitted on the training sessions (``gen``; on a trace with parent links and
          hash ids, i.e. Weka, the complete generator, native profile: side calls, fan-out, fill)
  naive   independent per-request draws (``phi.anchor_bad``)
All four go on the same seeded Poisson start schedule and are swept over the TTL grid, unbounded,
and the LRU capacity grid at every rate of the configuration.

Seeds (all derived from the split index i): split = i (as in evaluate.py); replay, naive and the
schedule use seed i; the generator uses seed 1000 * i.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from agentgen.sessions import phi
from agentgen.sessions.generate import _has_parents, fit, generate_sessions
from agentgen.sessions.types import to_unified

from . import core


def unit_path(cfg, source: str, split: int):
    return cfg.out / "exp_a" / source / f"split_{split}.parquet"


def make_ours(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    m = fit(train, pool_df=train) if _has_parents(train) else fit(train)
    return to_unified(generate_sessions(m, n, seed=seed), validate=False)


def run_unit(cfg, source: str, split: int, max_roots: int | None = None, force: bool = False, log=print):
    p = unit_path(cfg, source, split)
    if p.exists() and not force:
        log(f"skip {p.name}: exists")
        return p
    tic = time.time()
    max_roots = max_roots or cfg.max_roots.get(source)
    df = core.load(source, max_roots)
    train, test = core.split_developers(df, split)
    del df
    n = int(core.root_ids(test).nunique())
    log(f"[{source} split {split}] train roots {core.root_ids(train).nunique()}, held-out roots {n} "
        f"(kernel {core.KERNEL}, loaded in {time.time() - tic:.0f}s)")
    builders = {"truth": lambda: test,
                "replay": lambda: phi.anchor_replay(train, n, split),
                "ours": lambda: make_ours(train, n, 1000 * split),
                "naive": lambda: phi.anchor_bad(train, n, split)}
    res = {}
    for w in core.WORKLOADS:                       # one workload in memory at a time
        t0 = time.time()
        d = builders[w]()
        t1 = time.time()
        res[w] = {name: core.sweep(d, cfg.ttls, cfg.caps_tok, rate, n_starts=n, seed=split) for name, rate in cfg.rates.items()}
        res[w]["ttl"] = next(iter(res[w].values()))
        r = res[w]["ttl"]
        log(f"    {w:<7} {r['engine']:<6} sessions={r['sessions']} calls={r['calls']} tokens={r['in_tokens']:.3g} "
            f"unbounded={r['hit_unbounded']:.4f} (build {t1 - t0:.0f}s, sweep {time.time() - t1:.0f}s, "
            f"peak {core.peak_rss_mb():.0f} MB)")
        del d
    core.write_unit(core.to_long(res), p, tic, source=source, split=split, heldout_roots=n,
                    max_roots=max_roots or 0, kernel=core.KERNEL, quick=cfg.quick)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=list(core.SOURCES))
    ap.add_argument("--split", type=int, required=True)
    ap.add_argument("--max-roots", type=int)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    run_unit(core.config(a.quick), a.source, a.split, a.max_roots, a.force)


if __name__ == "__main__":
    main()
