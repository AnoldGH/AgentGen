"""Configurations and paths of the enrichment experiment (ENRICH_NOTES.md).

Paths (all derived from the repository root; nothing is machine specific)
  data      $AGENTGEN_DATA, default <repo>/data/processed  (``tracelab.parquet``,
            ``copilot_azure_sample.parquet``, ``copilot_azure.parquet``)
  results   $AGENTGEN_ENRICH_OUT, default <repo>/experiments/sessions/enrich/out
            (quick mode: the same with the suffix ``_quick``)
  figures   <repo>/presentation/figs/enrich_*.{png,pdf}   (quick mode: <results>/figs)
  notes     <repo>/experiments/sessions/enrich/ENRICH_NOTES.md   (quick mode: <results>/ENRICH_NOTES.md)

Pool grids map a pool size to the number of independent pools; "all" is every session
(Copilot-Azure) or every training developer (TraceLab) of the pool universe.
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = Path(os.environ.get("AGENTGEN_DATA") or ROOT / "data" / "processed").expanduser()
SOURCES = ("copilot", "tracelab")
SOURCE_CODE = {"copilot": 0, "tracelab": 1}
UNIT = {"copilot": "sessions", "tracelab": "developers"}
FILES = {"copilot_pool": "copilot_azure_sample.parquet", "copilot_full": "copilot_azure.parquet",
         "tracelab": "tracelab.parquet"}

FULL = {
    "name": "full",
    "N": 5000,                          # sessions per workload
    "truth_n": 40000, "ref_n": 40000,    # Copilot: held-out truth and "fresh real" sets cut from the full release
    "pool_cap": None,                   # Copilot: cap on the pool universe (quick mode only)
    "splits": {"copilot": (0,), "tracelab": (0, 1, 2)},
    "b1": {"copilot": {5: 10, 10: 10, 25: 10, 50: 10, 100: 10, 200: 10, 500: 10, 1000: 10, 2000: 8, 5000: 6, 10000: 4, "all": 1},
           "tracelab": {1: 6, 2: 6, 5: 4, 10: 3, 20: 3, "all": 1}},
    "seeds_all": 3,                     # workload seeds of the "all" pool (other pools: 1)
    "ref_draws": 10,                    # B1: draws of N fresh real sessions (Copilot)
    "novelty_truth": 4000,              # held-out rows used as the novelty reference
    "cover": {"pools": {25: 3, 100: 3, 1000: 3, 5000: 2}, "grid": (25, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000),
              "n_target": 5000, "r_ref": 1000, "prec_n": 5000},
    "down": {"pools": {25: 6, 100: 6, 1000: 6}, "seeds": 5},
    "b3": {"copilot": {25: 5, 100: 5, 500: 5, 2000: 5}, "tracelab": {1: 2, 2: 2, 5: 2, 10: 2, 20: 2}},
    "interarrival_s": {"copilot": 5.0, "tracelab": 60.0},     # canonical Poisson start schedule
}

QUICK = {
    "name": "quick",
    "N": 300,
    "truth_n": 3000, "ref_n": 3000,
    "pool_cap": 1500,
    "splits": {"copilot": (0,), "tracelab": (0,)},
    "b1": {"copilot": {3: 1, 25: 2, 200: 1, "all": 1}, "tracelab": {1: 2, 3: 1}},
    "seeds_all": 2,
    "ref_draws": 2,
    "novelty_truth": 1000,
    "cover": {"pools": {25: 1, 200: 1}, "grid": (25, 100, 300, 1000), "n_target": 1000, "r_ref": 300, "prec_n": 300},
    "down": {"pools": {25: 2}, "seeds": 2},
    "b3": {"copilot": {25: 1, 200: 1}, "tracelab": {1: 1}},
    "interarrival_s": {"copilot": 5.0, "tracelab": 60.0},
}


def get(quick: bool = False) -> dict:
    return QUICK if quick else FULL


def out_dir(quick: bool = False) -> Path:
    base = Path(os.environ.get("AGENTGEN_ENRICH_OUT") or HERE / "out").expanduser()
    return base.with_name(base.name + "_quick") if quick else base


def fig_dir(quick: bool = False) -> Path:
    return out_dir(True) / "figs" if quick else ROOT / "presentation" / "figs"


def notes_path(quick: bool = False) -> Path:
    return out_dir(True) / "ENRICH_NOTES.md" if quick else HERE / "ENRICH_NOTES.md"


def nlabel(n) -> str:
    return "all" if str(n) == "all" else str(int(n))


def parse_n(s: str):
    return "all" if str(s) == "all" else int(s)
