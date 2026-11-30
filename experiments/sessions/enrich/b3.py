"""B3 unit (mixing real and generated sessions): one pool, four workloads of N sessions.

    python -m experiments.sessions.enrich.b3 --source copilot  --n 100 --pool 3  [--quick] [--force]
    python -m experiments.sessions.enrich.b3 --source tracelab --split 1 --n 5 --pool 0

  replay   the pool resampled with replacement                                   (real only)
  mix      every pool session once + (N - n) generated sessions                  (the practical use)
  mix50    N/2 resampled pool sessions + N/2 generated sessions
  ours     N generated sessions                                                  (generated only)

All four come from the same pool and the same fitted generator, and ``mix`` / ``mix50`` take
their generated part from the ``ours`` workload, so the comparison inside a unit is paired.
Pools are those of B1 (same indices, same sessions). Result:
``<out>/b3/<source>/s<split>_n<n>_pool<j>.csv`` in the format of ``b1``. When the generator cannot
be fitted the three workloads that need it are recorded as FAILED. Needs ``prepare``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import common as C
from . import config as K

METHODS = ("replay", "mix", "mix50", "ours")


def result_path(quick: bool, source: str, split: int, n, pool: int) -> Path:
    return K.out_dir(quick) / "b3" / source / f"s{split}_n{K.nlabel(n)}_pool{pool}.csv"


def compute(cfg: dict, quick: bool, source: str, split: int, n, pool_i: int) -> list:
    N = cfg["N"]
    R = C.truth_summary(quick, source, split)
    pool, n_num = C.draw_pool(cfg, source, split, n, pool_i)
    ids = C.unit_ids(source, split, n, pool_i)
    meta = C.unit_meta(cfg, source, split, n, pool_i, n_num)
    out = C.rows(meta, "truth", C.raw_values(R))
    pf = C.phi.session_features(pool, engine="closed")

    def scorer(d):
        return C.score(d, R, cfg, source, pf)
    model, finfo, note = C.fit_model(pool)
    out.extend(C.rows(meta, "info", {"pool_sessions": float(len(pf)), "pool_calls": float(len(pool)), "N": float(N),
                                     "generated_share_mix": max(0.0, 1.0 - len(pf) / N), **finfo}, note))
    C.attempt(out, meta, "replay", lambda: C.wl_replay(pool, N, C.sseed(C.S_REPLAY, *ids, 0)), scorer)
    ours = None
    if model is not None:
        ours = C.attempt(out, meta, "ours", lambda: C.wl_generate(model, N, C.sseed(C.S_GEN, *ids, 0)), scorer)
    if ours is None:
        why = "generator could not be fitted: " + note if model is None else "generation failed"
        for name in ("mix", "mix50") + (("ours",) if model is None else ()):
            out.extend(C.rows(meta, name, {"FAILED": 1.0}, why))
        return out
    C.attempt(out, meta, "mix", lambda: C.wl_mix(pool, ours, N, C.sseed(C.S_MIX, *ids, 0)), scorer)
    C.attempt(out, meta, "mix50", lambda: C.wl_mix50(pool, ours, N, C.sseed(C.S_MIX, *ids, 1)), scorer)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=K.SOURCES)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--n", required=True, help="pool size (sessions or developers) or 'all'")
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = K.get(a.quick)
    n = K.parse_n(a.n)
    C.run_unit(result_path(a.quick, a.source, a.split, n, a.pool), a.force,
               lambda: compute(cfg, a.quick, a.source, a.split, n, a.pool))


if __name__ == "__main__":
    main()
