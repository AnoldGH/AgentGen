"""W4: fit, describe and validate the subagent fan-out model on the full Weka release.

    python -m experiments.sessions.fanout_validate [--splits 10] [--seeds 2] [--quick]

Writes to experiments/sessions/out/fanout/:
    fanout_model.yaml       the model fitted on all root sessions (every choice, parameter, n, fit)
    characterization.yaml   descriptive statistics of fan-out on the 393 roots
    validation.csv          one row per variant x split x seed x metric
    validation_summary.csv  mean and sd per variant and metric, with the floor and the verdict
    validation_stats.csv    the underlying shares / medians, real vs. sampled

Protocol. Weka has no developer ids, so the split is over ROOT SESSIONS (70/30), not developers
as in evaluate.py; two sessions of one developer can land on both sides, which makes floor and
model look slightly better than a developer split would. Per split:
    floor    real train roots vs. real test roots (no model): the floor of CONTRACT_sessions.md;
    floor_n  a random subset of the train roots of the SAME SIZE as the test set vs. the test
             roots. A sampled set has as many sessions as the test set, so this is the floor a
             perfect model would reach; `floor` (275 vs. 118 roots) is easier to reach;
    model    fit on train roots; sample fan-out for every test root (its own features and its real
             call timeline as the parent); compare with the real test roots;
    bucket=<f>  the same with another bucket feature, or none (1 bucket);
    bad      i.i.d. per call: every parent call spawns one child with the pooled training
             probability; child features drawn independently from the training marginals; no
             batches, no root effect, no join.
A metric is "good" when model mean <= floor mean + 1 sd of the floor over splits, "bad" when it is
no better than the bad anchor, else "between" (CONTRACT_sessions.md decision rule). `verdict` uses
`floor`, `verdict_n` uses `floor_n`. The child-length metrics cannot separate the model from the bad
anchor by construction: the bad anchor resamples the training children, which is the floor.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import agentgen  # noqa: F401  (sets MKL_THREADING_LAYER)
import numpy as np
import pandas as pd
import yaml

from agentgen.schema import read_parquet
from agentgen.sessions import fanout as F

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "weka_full.parquet"
OUT = Path(__file__).resolve().parent / "out" / "fanout"
TRAIN_FRAC = 0.7
VARIANTS = {"model": dict(bucket_feature="calls", n_buckets=3),
            "bucket=duration_s": dict(bucket_feature="duration_s", n_buckets=3),
            "bucket=in_med": dict(bucket_feature="in_med", n_buckets=3),
            "bucket=none": dict(bucket_feature="calls", n_buckets=1)}


def split_roots(roots: pd.Index, seed: int):
    rng = np.random.default_rng(1000 + seed)
    p = rng.permutation(len(roots))
    k = int(round(TRAIN_FRAC * len(roots)))
    return roots[np.sort(p[:k])], roots[np.sort(p[k:])]


def bad_sampler(train: F.FanoutTables):
    """i.i.d. per-call anchor (see module docstring)."""
    R, C = train.roots, train.children
    q = float(R["children"].sum() / R["calls"].sum())
    cols = {"calls": C["calls"].values, "duration_s": C["duration_s"].values, "first_prompt": C["in_first"].values,
            "in_tokens_med": C["in_med"].values, "out_tokens_med": C["out_med"].values}

    def sample(features, calls, rng):
        n = len(calls)
        out = []
        for e, k in enumerate(np.flatnonzero(rng.random(n) < q)):
            f = {name: float(v[rng.integers(len(v))]) for name, v in cols.items()}
            f["calls"] = int(f["calls"])
            out.append({"event": e, "spawn_call": int(k), "rank": 0, "batch_size": 1, "join": False,
                        "join_lag_s": 0.0, "start_in_stream": False, "start_frac": None,
                        "start_offset_s": 0.0, "features": f, "model_rel": "same", "depth": 1, "bucket": None})
        return out
    return sample


def run(tables: F.FanoutTables, splits, seeds, n_boot: int, log=print):
    rows, stats = [], []
    for sp in splits:
        tr_ids, te_ids = split_roots(tables.roots.index, sp)
        tr, te = tables.subset(tr_ids), tables.subset(te_ids)
        s_tr, s_te = F.summary_real(tr), F.summary_real(te)
        for m, v in F.compare(s_tr, s_te).items():
            rows.append(dict(variant="floor", split=sp, seed=0, metric=m, value=v))
        stats.append(dict(variant="real_test", split=sp, seed=0, **F._stats(s_te)))
        for sd in seeds:
            sub = np.random.default_rng([sp, sd, 11]).choice(len(tr_ids), size=len(te_ids), replace=False)
            for m, v in F.compare(F.summary_real(tables.subset(tr_ids[np.sort(sub)])), s_te).items():
                rows.append(dict(variant="floor_n", split=sp, seed=sd, metric=m, value=v))
        samplers = {"bad": bad_sampler(tr)}
        for name, kw in VARIANTS.items():
            samplers[name] = F.fit_fanout(tr, seed=sp, n_boot=n_boot, **kw).sample
        for name, fn in samplers.items():
            for sd in seeds:
                sim = F.summary_sampled(te.roots, fn, np.random.default_rng([sp, sd, 7]))
                for m, v in F.compare(s_te, sim).items():
                    rows.append(dict(variant=name, split=sp, seed=sd, metric=m, value=v))
                stats.append(dict(variant=name, split=sp, seed=sd, **F._stats(sim)))
        log(f"split {sp}: train {len(tr_ids)} roots ({int((tr.roots.children > 0).sum())} spawn), "
            f"test {len(te_ids)} ({int((te.roots.children > 0).sum())} spawn)")
    return pd.DataFrame(rows), pd.DataFrame(stats)


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby(["metric", "variant"])["value"]
    mean, sd = g.mean().unstack("variant"), g.std(ddof=1).unstack("variant")
    out = pd.DataFrame(index=F.METRICS)
    for v in ["floor", "floor_n"] + [c for c in mean.columns if c not in ("floor", "floor_n")]:
        out[v] = mean[v]
        out[v + "_sd"] = sd[v]
    for name, fl in (("verdict", "floor"), ("verdict_n", "floor_n")):
        thr = out[fl] + out[fl + "_sd"]
        out[name] = np.where(out["model"] <= thr, "good",
                             np.where(out["model"] >= out["bad"], "bad", "between"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap replicates, 3 splits")
    ap.add_argument("--data", default=str(DATA))
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = read_parquet(a.data, columns=F.NEED + ["model"])
    tables = F.extract(df)
    print(f"extract: {len(tables.roots)} roots, {len(tables.children)} children, "
          f"{len(tables.events)} events ({time.time() - t0:.0f}s)")
    with open(OUT / "characterization.yaml", "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(F.characterize(tables), f, sort_keys=False, width=110, default_flow_style=None)
    model = F.fit_fanout(tables, n_boot=50 if a.quick else F.N_BOOT)
    model.params["meta"]["fitted_on"] = Path(a.data).name
    model.to_yaml(OUT / "fanout_model.yaml")
    print(f"model -> {OUT / 'fanout_model.yaml'} ({time.time() - t0:.0f}s)")
    long, stats = run(tables, range(3 if a.quick else a.splits), range(a.seeds), n_boot=30)
    long.to_csv(OUT / "validation.csv", index=False)
    summ = summarize(long)
    summ.to_csv(OUT / "validation_summary.csv")
    st = stats.groupby("variant").mean(numeric_only=True).drop(columns=["split", "seed"])
    st.to_csv(OUT / "validation_stats.csv")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    print("\nDistances (mean over splits x seeds); floor = real train vs. real test")
    print(summ[["floor", "floor_sd", "floor_n", "floor_n_sd", "model", "model_sd", "bad", "bucket=none",
                "bucket=duration_s", "bucket=in_med", "verdict", "verdict_n"]])
    print("\nUnderlying statistics on the test roots (mean over splits x seeds)")
    print(st.T)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
