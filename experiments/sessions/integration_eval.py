"""Several variants on the same splits with ONE model fit per split, and the side-by-side table.

    python -m experiments.sessions.integration_eval run --variants full,full_simfill --source weka_full \
        --splits 0,1,2 --seeds 2 --part a          # appends to out/_integration/<source>/part_a.csv
    python -m experiments.sessions.integration_eval merge --source weka_full --splits 10 --seeds 2

Same protocol, splits, anchors and scoring as ``evaluate.py`` (its ``SplitContext``, variant
registry and ``anchors``). Why it exists: on Weka a fit takes about a minute and a process holds
2-3 GB (the hash ids), so ``evaluate --variant`` once per ablation refits the same model ten
times; here the variants of ``variants_full.py`` share the fit of a split, and disjoint split
lists can run as separate processes (``--part``). ``merge`` writes, for every variant found, the
same ``out/<variant>@<source>__NxM/metrics.csv`` and ``summary.csv`` as ``evaluate --variant``,
and ``out/_integration/<source>/table.csv``: anchors, every variant's mean error and verdict.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

import agentgen  # noqa: F401
from agentgen.sessions import phi

from . import evaluate as ev
from .registry import load_all


def _dir(source: str) -> Path:
    d = ev.OUT / "_integration" / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(names, source, splits, seeds, part, log=print):
    load_all()
    df = ev.load(source)
    p = _dir(source) / f"part_{part}.csv"
    done = pd.read_csv(p) if p.exists() else None
    for sp in splits:
        todo = [n for n in names if done is None
                or not ((done["variant"] == n) & (done["split"] == sp) & done["seed"].isin(seeds)).any()]
        if not todo:
            continue
        ctx = ev.SplitContext(df, sp)
        log(f"[split {sp}] held-out: {ctx.test['session_id'].nunique()} sessions, {ctx.n_sessions} roots")
        for name in todo:                      # saved after every variant: a crash loses one variant, not the split
            rows = []
            for s in seeds:
                tic = time.time()
                synth = phi._as_frame(ev.VARIANTS[name](ctx.train, ctx.n_sessions, s))
                t_gen = time.time() - tic
                tic = time.time()
                rows += ev._rows(name, sp, s, ctx.score(synth))
                log(f"  {name:<10} seed={s} sessions={synth['session_id'].nunique()} calls={len(synth)} "
                    f"(generate {t_gen:.1f}s, score {time.time() - tic:.1f}s)")
                del synth
            new = pd.DataFrame(rows)
            done = new if done is None else pd.concat([done, new], ignore_index=True)
            done.to_csv(p, index=False)


def merge(source, splits, seeds, log=print):
    load_all()
    d = _dir(source)
    parts = [pd.read_csv(p) for p in sorted(d.glob("part_*.csv"))]
    own = pd.concat(parts, ignore_index=True).drop_duplicates(["variant", "split", "seed", "metric"], keep="last")
    own = own[own["split"].isin(splits) & own["seed"].isin(seeds)]
    anc = ev.anchors(ev.load(source), source, splits, seeds, True, log)
    wide = anc.pivot_table(index=["split", "seed", "metric"], columns="variant", values="value").reset_index()
    table, n_runs = None, {}
    for name, g in own.groupby("variant", sort=False):
        n_runs[name] = len(g.drop_duplicates(["split", "seed"]))
        keys = set(zip(g["split"], g["seed"]))
        a = anc[[k in keys for k in zip(anc["split"], anc["seed"])]]        # anchors on the runs this variant has
        long = pd.concat([a, g], ignore_index=True)
        t = phi.summary_table(long, name)
        m = g.merge(wide, on=["split", "seed", "metric"], how="left")
        m.insert(4, "level", m["metric"].map(phi.METRICS))
        out = ev.out_dir(name, source, splits, seeds)
        out.mkdir(parents=True, exist_ok=True)
        m[["variant", "split", "seed", "metric", "level", "value", *ev.ANCHORS]].to_csv(out / "metrics.csv", index=False)
        t.to_csv(out / "summary.csv")
        if table is None:
            table = t[["level", "floor", "sd", "replay", "bad"]].copy()
        table[name] = t[name]
        table[f"{name}:verdict"] = t["verdict"]
    table.to_csv(d / "table.csv")
    log(f"runs per variant: {n_runs}")
    log(ev._fmt(table[[c for c in table.columns if not c.endswith(':verdict')]]))
    for name in n_runs:
        v = table[f"{name}:verdict"].value_counts()
        log(f"{name}: " + ", ".join(f"{k or 'info'}={n}" for k, n in v.items()))
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "merge"))
    ap.add_argument("--variants", default="full")
    ap.add_argument("--source", default="weka_full")
    ap.add_argument("--splits", default="0,1,2", help="run: comma list of split seeds; merge: N (splits 0..N-1)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--part", default="a")
    a = ap.parse_args(argv)
    seeds = tuple(range(a.seeds))
    if a.cmd == "run":
        run(a.variants.split(","), a.source, tuple(int(x) for x in a.splits.split(",")), seeds, a.part)
    else:
        merge(a.source, tuple(range(int(a.splits))), seeds)


if __name__ == "__main__":
    main()
