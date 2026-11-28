"""CLI: python -m agentgen.ingest <source> [<source> ...] | all

Each source module exposes `OUTPUTS` (dict name -> callable returning a unified DataFrame) or
`load()` (single output named after the module). Results go to data/processed/<name>.parquet.
"""
from __future__ import annotations

import importlib
import sys
import time

from agentgen.schema import write_parquet
from .common import out_path

SOURCES = ["tracelab", "weka", "bailian", "mooncake", "azure2024", "burstgpt", "servegen_conv",
           "copilot_azure"]


def run(source: str, argv=()) -> None:
    mod = importlib.import_module(f"agentgen.ingest.{source}")
    outputs = mod.outputs(list(argv)) if hasattr(mod, "outputs") else {source: mod.load}
    for name, fn in outputs.items():
        t0 = time.time()
        df = fn()
        p = out_path(name)
        write_parquet(df, p)
        print(f"[{name}] {len(df):,} rows, {df['session_id'].nunique():,} sessions -> {p} "
              f"({time.time() - t0:.0f}s)", flush=True)
        del df


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__); print("sources:", ", ".join(SOURCES)); return
    src, rest = argv[0], argv[1:]
    for s in (SOURCES if src == "all" else [src]):
        run(s, rest)


if __name__ == "__main__":
    main()
