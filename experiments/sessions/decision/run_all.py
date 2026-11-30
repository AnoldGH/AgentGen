"""Decision experiments: list the units, or run everything on one machine.

    python -m experiments.sessions.decision.run_all --list-units [--quick]   # one command line per unit
    python -m experiments.sessions.decision.run_all --quick                  # validate + every unit + report, minutes
    python -m experiments.sessions.decision.run_all                          # the same at full size (hours; use the cluster)

On a cluster: write ``--list-units`` to a file, run line $SLURM_ARRAY_TASK_ID of it per array
task (units are independent, skip themselves when their result exists, and write atomically),
then run ``python -m experiments.sessions.decision.report``.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time

from . import core

PKG = "experiments.sessions.decision"


def units(cfg) -> list:
    """Argument lists (after ``python -m``) of every unit of the configuration."""
    q = ["--quick"] if cfg.quick else []
    out = []
    for source, n in cfg.splits_a.items():
        out += [[f"{PKG}.exp_a", "--source", source, "--split", str(i), *q] for i in range(n)]
    out += [[f"{PKG}.exp_c", "--part", "whatif_tracelab", "--split", str(i), *q] for i in range(cfg.whatif_splits)]
    out += [[f"{PKG}.exp_c", "--part", "sanity_tracelab", "--split", str(i), *q] for i in range(cfg.sanity_splits)]
    out += [[f"{PKG}.exp_c", "--part", "whatif_weka", "--split", str(i), *q] for i in range(cfg.weka_c_splits)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--list-units", action="store_true")
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args(argv)
    cfg = core.config(a.quick)
    us = units(cfg)
    if a.list_units:
        for u in us:
            print("python -m " + " ".join(shlex.quote(x) for x in u))
        return
    q = ["--quick"] if a.quick else []
    todo = ([] if a.no_validate else [[f"{PKG}.validate", *q]]) + us + [[f"{PKG}.report", *q]]
    failed = []
    for u in todo:                                  # one process per unit: memory is returned between units
        tic = time.time()
        print(f"\n>>> python -m {' '.join(u)}", flush=True)
        rc = subprocess.call([sys.executable, "-m", *u], cwd=str(core.ROOT))
        print(f"<<< exit {rc} after {time.time() - tic:.0f}s", flush=True)
        if rc:
            failed.append(" ".join(u))
    if failed:
        sys.exit("FAILED units:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
