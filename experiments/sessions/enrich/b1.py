"""B1 unit (learning curves): one pool, every method, scored against the held-out truth.

    python -m experiments.sessions.enrich.b1 --source copilot  --n 100 --pool 3  [--quick] [--force]
    python -m experiments.sessions.enrich.b1 --source tracelab --split 1 --n 5 --pool 0
    python -m experiments.sessions.enrich.b1 --source copilot  --ref --pool 2       # N fresh real sessions

``--n``: pool size in sessions (copilot) or developers (tracelab), or ``all``. The unit draws the
pool, builds a workload of N sessions with each method (``common``: replay, naive, ours, ours_h05)
and scores it (``common.score``); the ``all`` pool does this for ``seeds_all`` workload seeds.
Result: ``<out>/b1/<source>/s<split>_n<n>_pool<j>.csv`` (``ref_pool<j>.csv`` for ``--ref``), long
format: source, split, n, n_label, pool, seed, method, metric, value, note. Rows of method
``truth`` hold the truth's raw tail values, ``info`` the pool and generator diagnostics, ``unit``
the wall time and peak memory. A generator that cannot be fitted or fails to generate is recorded
(``fit_failed`` = 1 / a ``FAILED`` row with the error in ``note``); the unit still finishes.
Needs ``prepare --source <source>``.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import common as C
from . import config as K


def result_path(quick: bool, source: str, split: int, n, pool: int, ref: bool = False) -> Path:
    name = f"ref_pool{pool}.csv" if ref else f"s{split}_n{K.nlabel(n)}_pool{pool}.csv"
    return K.out_dir(quick) / "b1" / source / name


def compute(cfg: dict, quick: bool, source: str, split: int, n, pool_i: int, ref: bool = False) -> list:
    N = cfg["N"]
    R = C.truth_summary(quick, source, split)
    out = []
    if ref:                                                # N fresh real sessions from the REF set
        F = C.Frame(C.load_cached_frame(quick, "copilot_ref"))
        meta = {"source": source, "split": split, "n": N, "n_label": "ref", "pool": pool_i, "seed": 0}
        df = F.take(C.rng_of(C.S_REF, pool_i).choice(len(F), min(N, len(F)), replace=False))
        C.attempt(out, meta, "real", lambda: df, lambda d: C.score(d, R, cfg, source))
        return out
    pool, n_num = C.draw_pool(cfg, source, split, n, pool_i)
    ids = C.unit_ids(source, split, n, pool_i)
    meta = C.unit_meta(cfg, source, split, n, pool_i, n_num)
    out.extend(C.rows(meta, "truth", C.raw_values(R)))
    pf = C.phi.session_features(pool, engine="closed")
    info = {"pool_sessions": float(len(pf)), "pool_calls": float(len(pool)), "N": float(N)}

    def scorer(d):
        return C.score(d, R, cfg, source, pf)
    model, finfo, note = C.fit_model(pool)
    info.update(finfo)
    out.extend(C.rows(meta, "info", info, note))
    for seed in range(cfg["seeds_all"] if n == "all" else 1):
        m = {**meta, "seed": seed}
        C.attempt(out, m, "replay", lambda: C.wl_replay(pool, N, C.sseed(C.S_REPLAY, *ids, seed)), scorer)
        C.attempt(out, m, "naive", lambda: C.wl_naive(pool, N, C.sseed(C.S_NAIVE, *ids, seed)), scorer)
        if model is None:
            for name in ("ours", "ours_h05"):
                out.extend(C.rows(m, name, {"FAILED": 1.0}, "generator could not be fitted: " + note))
            continue
        C.attempt(out, m, "ours", lambda: C.wl_generate(model, N, C.sseed(C.S_GEN, *ids, seed)), scorer)
        C.attempt(out, m, "ours_h05", lambda: C.wl_generate(model, N, C.sseed(C.S_GEN_H, *ids, seed), h=0.5), scorer)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=K.SOURCES)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--n", default=None, help="pool size (sessions or developers) or 'all'")
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--ref", action="store_true", help="score N fresh real sessions instead of a pool (copilot)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if not a.ref and a.n is None:
        ap.error("give --n or --ref")
    if a.ref and a.source != "copilot":
        ap.error("--ref exists for copilot only")
    cfg = K.get(a.quick)
    n = None if a.ref else K.parse_n(a.n)
    C.run_unit(result_path(a.quick, a.source, a.split, n, a.pool, a.ref), a.force,
               lambda: compute(cfg, a.quick, a.source, a.split, n, a.pool, a.ref))


if __name__ == "__main__":
    main()
