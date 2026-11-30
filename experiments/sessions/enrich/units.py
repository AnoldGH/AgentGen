"""The units of the enrichment experiment, one command line per unit.

    python -m experiments.sessions.enrich.units                     # every main unit of the full experiment
    python -m experiments.sessions.enrich.units --stage prepare     # the commands to run first, once
    python -m experiments.sessions.enrich.units --missing           # only units whose result file is absent
    python -m experiments.sessions.enrich.units --count             # number of units per experiment
    python -m experiments.sessions.enrich.units --quick ...         # the same for the quick configuration

A Slurm array job runs line $SLURM_ARRAY_TASK_ID of the main list (after the prepare commands
have finished); lines are in a fixed order, heaviest units first within each experiment.
Commands are relative to the repository root (``cd`` there first).
"""
from __future__ import annotations

import argparse

from . import b1, b2, b3
from . import config as K

PY = "python -m experiments.sessions.enrich"


def _size(n) -> float:
    return float("inf") if n == "all" else float(n)


def prepare_units(quick: bool = False) -> list:
    q = " --quick" if quick else ""
    return [{"exp": "prepare", "cmd": f"{PY}.prepare --source {s}{q}", "path": None, "source": s, "n": None} for s in K.SOURCES]


def main_units(quick: bool = False) -> list:
    cfg = K.get(quick)
    q = " --quick" if quick else ""
    out = []
    for src in K.SOURCES:
        for sp in cfg["splits"][src]:
            for n, reps in sorted(cfg["b1"][src].items(), key=lambda kv: -_size(kv[0])):
                for p in range(reps):
                    out.append({"exp": "b1", "source": src, "n": n,
                                "cmd": f"{PY}.b1 --source {src} --split {sp} --n {K.nlabel(n)} --pool {p}{q}",
                                "path": b1.result_path(quick, src, sp, n, p)})
    for p in range(cfg["ref_draws"]):
        out.append({"exp": "b1", "source": "copilot", "n": "ref", "cmd": f"{PY}.b1 --source copilot --ref --pool {p}{q}",
                    "path": b1.result_path(quick, "copilot", 0, None, p, ref=True)})
    for part, grid in (("cover", cfg["cover"]["pools"]), ("down", cfg["down"]["pools"])):
        for n, reps in sorted(grid.items(), key=lambda kv: -_size(kv[0])):
            for p in range(reps):
                out.append({"exp": f"b2-{part}", "source": "copilot", "n": n,
                            "cmd": f"{PY}.b2 --part {part} --n {K.nlabel(n)} --pool {p}{q}",
                            "path": b2.result_path(quick, part, n, p)})
    out.append({"exp": "b2-cover", "source": "copilot", "n": "ref", "cmd": f"{PY}.b2 --part cover --ref{q}",
                "path": b2.result_path(quick, "cover", ref=True)})
    for src in K.SOURCES:
        for sp in cfg["splits"][src]:
            for n, reps in sorted(cfg["b3"][src].items(), key=lambda kv: -_size(kv[0])):
                for p in range(reps):
                    out.append({"exp": "b3", "source": src, "n": n,
                                "cmd": f"{PY}.b3 --source {src} --split {sp} --n {K.nlabel(n)} --pool {p}{q}",
                                "path": b3.result_path(quick, src, sp, n, p)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stage", default="main", choices=("prepare", "main", "all"))
    ap.add_argument("--missing", action="store_true", help="only units without a result file")
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args(argv)
    us = (prepare_units(a.quick) if a.stage in ("prepare", "all") else []) + (main_units(a.quick) if a.stage in ("main", "all") else [])
    if a.missing:
        us = [u for u in us if u["path"] is None or not u["path"].exists()]
    if a.count:
        cnt = {}
        for u in us:
            cnt[(u["exp"], u["source"])] = cnt.get((u["exp"], u["source"]), 0) + 1
        for k, v in cnt.items():
            print(f"{k[0]:<9} {k[1]:<9} {v}")
        print(f"total {len(us)}")
        return
    for u in us:
        print(u["cmd"])


if __name__ == "__main__":
    main()
