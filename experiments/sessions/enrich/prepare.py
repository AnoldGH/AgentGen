"""Prepare unit: build the cache every other unit reads. Run it ONCE per source before the array job.

    python -m experiments.sessions.enrich.prepare --source copilot  [--quick] [--force]
    python -m experiments.sessions.enrich.prepare --source tracelab [--quick] [--force]

copilot   cuts TRUTH and REF out of the full release (``copilot_truth.parquet``,
          ``copilot_ref.parquet``), summarizes the truth (``summary_copilot_s0.pkl``), computes the
          features of REF in a fixed random order (``copilot_ref_feats.pkl``) and the coverage
          radii of B2b (``cover_space.json``).
tracelab  one truth summary per developer split (``summary_tracelab_s<split>.pkl``).

Files that exist are kept (``--force`` rebuilds). Each is written under a temporary name and
renamed. Units never write here, so nothing needs a lock: start the units after this command
has returned. The pickles hold pandas objects: prepare and the units must use the same environment.
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np

from . import common as C
from . import config as K


def _pickle(path, obj):
    def write(p):
        with open(p, "wb") as fh:
            pickle.dump(obj, fh, protocol=4)
    C.atomic(path, write)


def nn_dist(A: np.ndarray, B: np.ndarray, chunk: int = 500) -> np.ndarray:
    """Euclidean distance from each row of A to its nearest row of B."""
    out = np.empty(len(A))
    if not len(B):
        out[:] = np.inf
        return out
    b2 = (B ** 2).sum(1)
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        d = (a ** 2).sum(1)[:, None] - 2.0 * a @ B.T + b2[None, :]
        out[i:i + chunk] = np.sqrt(np.maximum(d.min(1), 0.0))
    return out


def zspace(truth_feats, feats):
    """Coverage space of B2b: ``phi._novelty_space`` fitted on the truth features."""
    return C.phi._novelty_space(truth_feats, [feats])[1][0]


def targets(truth_feats, cfg) -> np.ndarray:
    """Standardized held-out points whose coverage is measured (a fixed random subset of TRUTH)."""
    Zt = C.phi._novelty_space(truth_feats, [])[0]
    k = min(cfg["cover"]["n_target"], len(Zt))
    return Zt[np.sort(C.rng_of(C.S_TARGET).choice(len(Zt), k, replace=False))]


def run(source: str, quick: bool = False, force: bool = False, log=print) -> None:
    cfg = K.get(quick)
    tic = time.time()

    def todo(name):
        return force or not C.cache_file(quick, name).exists()
    if source == "tracelab":
        df = None
        for sp in cfg["splits"]["tracelab"]:
            name = f"summary_tracelab_s{sp}.pkl"
            if todo(name):
                df = C.load_source("tracelab") if df is None else df
                _, test = C.ev.split_developers(df, sp)
                _pickle(C.cache_file(quick, name), C.phi.summarize(test, engine="closed", lru=False))
                log(f"[prepare] {name} ({time.time() - tic:.0f}s)")
    else:
        if todo("copilot_truth.parquet") or todo("copilot_ref.parquet"):
            import pyarrow.parquet as pq
            for k, t in C.cut_copilot(cfg).items():
                C.atomic(C.cache_file(quick, f"copilot_{k}.parquet"), lambda p, t=t: pq.write_table(t, p))
            log(f"[prepare] truth and ref frames ({time.time() - tic:.0f}s)")
        if todo("summary_copilot_s0.pkl"):
            _pickle(C.cache_file(quick, "summary_copilot_s0.pkl"),
                    C.phi.summarize(C.load_cached_frame(quick, "copilot_truth"), engine="closed", lru=False))
            log(f"[prepare] truth summary ({time.time() - tic:.0f}s)")
        if todo("copilot_ref_feats.pkl"):
            f = C.phi.session_features(C.load_cached_frame(quick, "copilot_ref"), extra=True, engine="closed")
            f = f.iloc[C.rng_of(C.S_REF, 99).permutation(len(f))].reset_index(drop=True)   # random order: prefixes are samples
            _pickle(C.cache_file(quick, "copilot_ref_feats.pkl"), f)
        if todo("cover_space.json"):
            tf = C.truth_summary(quick, "copilot", 0)["feats"]
            ref = C.load_pickle(quick, "copilot_ref_feats.pkl")
            d = nn_dist(targets(tf, cfg), zspace(tf, ref)[:cfg["cover"]["r_ref"]])
            C.write_json(C.cache_file(quick, "cover_space.json"),
                         {"r50": float(np.median(d)), "r25": float(np.percentile(d, 25)), "r_ref": cfg["cover"]["r_ref"]})
            log(f"[prepare] coverage radii ({time.time() - tic:.0f}s)")
    log(f"[prepare] {source} ready in {C.cache_dir(quick)} ({time.time() - tic:.0f}s, peak {C.peak_rss_mb():.0f} MB)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=K.SOURCES)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    run(a.source, a.quick, a.force)


if __name__ == "__main__":
    main()
