"""Run the whole enrichment experiment on one machine: prepare, every unit, report.

    python -m experiments.sessions.enrich.run_all --quick            # smoke test, a few minutes
    python -m experiments.sessions.enrich.run_all [--workers 8]      # full size: hours; meant for a cluster instead

On a cluster run the three stages yourself: the ``prepare`` commands once, the lines of
``python -m experiments.sessions.enrich.units`` as an array job, then
``python -m experiments.sessions.enrich.report``. Here the units are started as subprocesses,
``--workers`` at a time; finished units are skipped (``--force`` recomputes them). A unit that
exits with an error is reported and the rest continue; the report runs on what exists.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from . import config as K
from . import units


def _run(cmd: str, force: bool) -> tuple:
    args = shlex.split(cmd)
    args[0] = sys.executable                       # the interpreter that runs this script
    if force:
        args.append("--force")
    tic = time.time()
    r = subprocess.run(args, cwd=str(K.ROOT), capture_output=True, text=True)
    return cmd, r.returncode, time.time() - tic, (r.stdout + r.stderr).strip().splitlines()[-3:]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute finished units and the cache")
    ap.add_argument("--workers", type=int, default=4, help="units run at once (a full-size unit needs up to 6 GB)")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args(argv)
    tic = time.time()
    failed = []
    for u in units.prepare_units(a.quick):
        cmd, rc, dt, tail = _run(u["cmd"], a.force)
        print(f"[{dt:5.0f}s] rc={rc} {cmd}", flush=True)
        if rc:
            print("\n".join(tail))
            raise SystemExit("prepare failed")
    todo = units.main_units(a.quick)
    if not a.force:
        todo = [u for u in todo if not u["path"].exists()]
    print(f"{len(todo)} units to run, {a.workers} at a time", flush=True)
    with ThreadPoolExecutor(max_workers=max(a.workers, 1)) as ex:
        for cmd, rc, dt, tail in ex.map(lambda u: _run(u["cmd"], a.force), todo):
            print(f"[{dt:5.0f}s] rc={rc} {cmd}", flush=True)
            if rc:
                failed.append(cmd)
                print("    " + "\n    ".join(tail), flush=True)
    if not a.no_report:
        from . import report
        report.run(a.quick)
    print(f"done in {(time.time() - tic) / 60:.1f} min; {len(failed)} unit(s) exited with an error")
    for c in failed:
        print("  FAILED:", c)


if __name__ == "__main__":
    main()
