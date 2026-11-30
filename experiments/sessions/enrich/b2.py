"""B2 units (what repetition costs), Copilot-Azure. Two parts, one pool per unit.

    python -m experiments.sessions.enrich.b2 --part cover --n 100 --pool 0  [--quick] [--force]
    python -m experiments.sessions.enrich.b2 --part cover --ref              # N fresh real sessions
    python -m experiments.sessions.enrich.b2 --part down  --n 100 --pool 0

``cover``  (B2a + B2b) For workload sizes N of the grid, replay(n) and ours(n) at size N:
  distinct / dup_share   number of distinct sessions and share of exact duplicates
                         (``common.session_signatures``)
  cov_r50 / cov_r25      share of held-out sessions (a fixed subset of TRUTH) with a workload
                         session within the radius, in the standardized feature space of
                         ``phi._novelty_space`` fitted on the truth (log10(1+x), shares linear,
                         NaN -> 0 plus a missing indicator). r50 / r25 = median / lower quartile
                         of the distance from a held-out session to its nearest neighbour among
                         ``r_ref`` fresh real sessions, so r_ref fresh real sessions cover 50% /
                         25% of the population by construction.
  prec_r50 / prec_r25    share of the workload's first ``prec_n`` sessions with a held-out session
                         (all of TRUTH) within the radius: a generator that scatters sessions
                         where no real one lives covers more and has a lower precision.
  ``--ref`` gives the same for N fresh real sessions (the first N of REF in a fixed random order).
  Generated sessions are measured on features recomputed from their calls, not on the sampled ones.
  Result: ``<out>/b2/cover_n<n>_pool<j>.csv`` / ``cover_ref.csv`` (wide: one row per method x N).

``down``  (B2c) Downstream estimates (``common.downstream``: peak and mean resident cache tokens,
  99th percentile and mean of calls in flight, on the fixed seeded Poisson start schedule) of
  replay(n) and ours(n) workloads of N sessions for ``seeds`` workload seeds of the same pool.
  The spread over seeds is the run-to-run noise a user of one pool sees; the spread over pools
  is the uncertainty that comes from owning only n sessions. The value from N real held-out
  sessions comes from the ``b1 --ref`` units. Result: ``<out>/b2/down_n<n>_pool<j>.csv`` (long).
Needs ``prepare --source copilot``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import common as C
from . import config as K
from .prepare import nn_dist, targets, zspace


def result_path(quick: bool, part: str, n=None, pool: int = 0, ref: bool = False) -> Path:
    name = f"{part}_ref.csv" if ref else f"{part}_n{K.nlabel(n)}_pool{pool}.csv"
    return K.out_dir(quick) / "b2" / name


def _curve(tgt, Zt, W, sig, grid, radii, prec_n) -> list:
    """Coverage, precision and duplicates of the prefixes W[:N], N in grid."""
    out, dmin, a = [], np.full(len(tgt), np.inf), 0
    prec = nn_dist(W[:prec_n], Zt)
    for N in grid:
        if N > len(W):
            break
        dmin = np.minimum(dmin, nn_dist(tgt, W[a:N]))
        a = N
        rec = {"N": N, "distinct": float(len(set(sig[:N]))) if sig is not None else float(N)}
        rec["dup_share"] = 1.0 - rec["distinct"] / N
        for k, r in radii.items():
            rec[f"cov_{k}"] = float((dmin <= r).mean())
            rec[f"prec_{k}"] = float((prec[:N] <= r).mean())
        out.append(rec)
    return out


def compute_cover(cfg: dict, quick: bool, n, pool_i: int, ref: bool = False) -> list:
    cc = cfg["cover"]
    tf = C.truth_summary(quick, "copilot", 0)["feats"]
    sp = json.loads(C._need(C.cache_file(quick, "cover_space.json")).read_text(encoding="utf-8"))
    radii = {"r50": sp["r50"], "r25": sp["r25"]}
    Zt = C.phi._novelty_space(tf, [])[0]
    tgt = targets(tf, cfg)
    base = {"source": "copilot", "split": 0, "pool": pool_i, "seed": 0, "radius_r50": radii["r50"], "radius_r25": radii["r25"]}
    if ref:
        W = zspace(tf, C.load_pickle(quick, "copilot_ref_feats.pkl"))
        return [{**base, "n": 0, "n_label": "ref", "method": "real", **r} for r in _curve(tgt, Zt, W, None, cc["grid"], radii, cc["prec_n"])]
    pool, n_num = C.draw_pool(cfg, "copilot", 0, n, pool_i)
    ids = C.unit_ids("copilot", 0, n, pool_i)
    base.update({"n": n_num, "n_label": K.nlabel(n)})
    grid = [N for N in cc["grid"] if N >= n_num] or [max(cc["grid"])]
    Nmax = max(grid)
    out = []
    # replay: Nmax draws with replacement, in draw order
    P = C.Frame(C._sorted(pool))
    Wp = zspace(tf, C.phi.session_features(P.df, extra=True, engine="closed"))      # rows in session_id order = P.ids order
    draws = C.rng_of(C.S_COVER, *ids).integers(0, len(P), Nmax)
    sig_p = C.session_signatures(P.df)
    for r in _curve(tgt, Zt, Wp[draws], [sig_p[i] for i in draws], grid, radii, cc["prec_n"]):
        out.append({**base, "method": "replay", **r})
    model, finfo, note = C.fit_model(pool)
    if model is None:
        out.append({**base, "method": "ours", "N": np.nan, "note": "generator could not be fitted: " + note})
        return out
    try:
        for name, h in (("ours", None), ("ours_h05", 0.5)):
            g = C.wl_generate(model, Nmax, C.sseed(C.S_GEN, *ids, 0), h=h)
            order = {s: i for i, s in enumerate(g["session_id"].unique())}          # generation order
            gf = C.phi.session_features(g, extra=True, engine="closed")
            gf = gf.iloc[np.argsort([order[s] for s in gf["session_id"]])]
            for r in _curve(tgt, Zt, zspace(tf, gf), C.session_signatures(g), grid, radii, cc["prec_n"]):
                out.append({**base, "method": name, **r})
    except Exception:
        out.append({**base, "method": "ours", "N": np.nan, "note": "generation failed: " + C.err_text()})
    return out


def compute_down(cfg: dict, quick: bool, n, pool_i: int) -> list:
    N, tau = cfg["N"], cfg["interarrival_s"]["copilot"]
    pool, n_num = C.draw_pool(cfg, "copilot", 0, n, pool_i)
    ids = C.unit_ids("copilot", 0, n, pool_i)
    meta = C.unit_meta(cfg, "copilot", 0, n, pool_i, n_num)
    out = []
    model, finfo, note = C.fit_model(pool)
    out.extend(C.rows(meta, "info", finfo, note))

    def scorer(d):
        return {f"ds_{k}": v for k, v in C.downstream(d, tau).items()}
    for seed in range(cfg["down"]["seeds"]):
        m = {**meta, "seed": seed}
        C.attempt(out, m, "replay", lambda: C.wl_replay(pool, N, C.sseed(C.S_REPLAY, *ids, seed)), scorer)
        if model is None:
            out.extend(C.rows(m, "ours", {"FAILED": 1.0}, "generator could not be fitted: " + note))
            continue
        C.attempt(out, m, "ours", lambda: C.wl_generate(model, N, C.sseed(C.S_GEN, *ids, seed)), scorer)
        C.attempt(out, m, "ours_h05", lambda: C.wl_generate(model, N, C.sseed(C.S_GEN_H, *ids, seed), h=0.5), scorer)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", required=True, choices=("cover", "down"))
    ap.add_argument("--n", default=None, help="pool size in sessions or 'all'")
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--ref", action="store_true", help="cover: N fresh real sessions instead of a pool")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.ref and a.part != "cover":
        ap.error("--ref exists for --part cover only")
    if not a.ref and a.n is None:
        ap.error("give --n or --ref")
    cfg = K.get(a.quick)
    n = None if a.ref else K.parse_n(a.n)
    path = result_path(a.quick, a.part, n, a.pool, a.ref)
    if a.part == "cover":
        C.run_unit(path, a.force, lambda: compute_cover(cfg, a.quick, n, a.pool, a.ref), wide=True)
    else:
        C.run_unit(path, a.force, lambda: compute_down(cfg, a.quick, n, a.pool))


if __name__ == "__main__":
    main()
