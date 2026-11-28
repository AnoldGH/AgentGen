"""Synthetic smoke test for the Section 1 pipeline.

``python -m experiments.s1.selftest [OUTDIR]`` writes small schema-conformant
parquet files that mimic the *shape* of each real source (which columns are
null, block sizes, hash scope, presence of sessions / clock), then runs
make_all against them with figures/tables redirected to OUTDIR.  The numbers
are synthetic and meaningless; this only checks that every code path runs and
degrades gracefully (e.g. sources without sessions, without hashes, without a
shared clock, and an entirely missing source).
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(1)


def _row(**kw):
    base = dict(source=None, client_id=None, session_id=None, parent_session_id=None, req_idx=None,
                turn_idx=None, kind=None, t_abs=None, t_rel=None, in_tokens=None, new_tokens=None,
                cached_tokens_reported=None, out_tokens=None, hash_ids=None, block_size=None,
                gap_before_s=None, tool_names=None, tool_latency_s=None, is_error=None)
    base.update(kw)
    return base


def agentic(src, n_sess=60, hashes="local", block=64, clock=True, sessions=True, users=8):
    rows, nxt = [], 10_000
    t0 = 0.0
    for s in range(n_sess):
        t0 += rng.exponential(900)
        t, ctx, chain = t0, int(rng.lognormal(9.5, 0.4)), []
        sys_blocks = list(range(0, 200))  # shared system prompt when hashes global
        k = 0
        for turn in range(rng.integers(1, 5)):
            for step in range(rng.integers(2, 25)):
                kind = "user" if step == 0 else "tool_result"
                gap = rng.lognormal(5, 1) if (step == 0 and turn > 0) else (rng.lognormal(0.5, 1) if step else 0.0)
                t += gap + rng.uniform(2, 15)
                new = int(rng.lognormal(6.5, 1.2)) + (int(rng.lognormal(7, 0.5)) if step == 0 else 0)
                ctx += new
                nb = ctx // block
                if hashes == "global":
                    base = sys_blocks
                    chain = base + chain[len(base):] if chain else list(base)
                keep = min(len(chain), (ctx - new) // block)
                chain = chain[:keep] + list(range(nxt, nxt + nb - keep)); nxt += max(0, nb - keep)
                h = chain if hashes != "none" else None
                if hashes == "local":
                    h = [x - chain[0] for x in chain]  # every session starts at 0
                rows.append(_row(source=src, client_id=f"u{s % users}" if users else None,
                                 session_id=f"{src}-{s}" if sessions else None, req_idx=k, turn_idx=turn,
                                 kind=kind, t_abs=t if clock else None, t_rel=t - t0, in_tokens=ctx,
                                 new_tokens=new, out_tokens=int(rng.lognormal(5, 1)),
                                 hash_ids=list(map(int, h)) if h is not None else None,
                                 block_size=block if h is not None else None,
                                 gap_before_s=gap if k else None))
                k += 1
    return pd.DataFrame(rows)


def chat(src, n_sess=400, sessions=True, hashes=True, block=16):
    rows, t0, nxt = [], 0.0, 10_000
    for s in range(n_sess):
        t0 += rng.exponential(20)
        t, ctx, chain = t0, 0, []
        for turn in range(rng.geometric(0.5)):
            gap = rng.lognormal(4.5, 1) if turn else 0.0
            t += gap
            new = int(rng.lognormal(6.3, 1))
            ctx += new
            nb = ctx // block
            keep = min(len(chain), (ctx - new) // block)
            chain = chain[:keep] + list(range(nxt, nxt + nb - keep)); nxt += max(0, nb - keep)
            out = int(rng.lognormal(5.3, 0.8))
            rows.append(_row(source=src, client_id=f"k{s % 30}", session_id=f"{src}-{s}" if sessions else None,
                             req_idx=turn, turn_idx=turn, kind="user", t_abs=t, t_rel=t - t0,
                             in_tokens=ctx, out_tokens=out, hash_ids=list(chain) if hashes else None,
                             block_size=block if hashes else None, gap_before_s=gap if turn else None))
            ctx += out
    return pd.DataFrame(rows)


def build(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    frames = {
        "bailian_chat": chat("bailian_chat", block=16),
        "bailian_coder": agentic("bailian_coder", hashes="global", block=16, users=0),
        "mooncake_conversation": chat("mooncake_conversation", sessions=False, block=512),
        "mooncake_toolagent": agentic("mooncake_toolagent", hashes="global", block=512, sessions=False, users=0),
        "tracelab": agentic("tracelab", hashes="none"),
        "weka": agentic("weka", hashes="local", clock=False, users=0),
        "azure_conv_2024": chat("azure_conv", sessions=False, hashes=False),
        "burstgpt": chat("burstgpt", sessions=False, hashes=False),
        "servegen_conv": chat("servegen_conv", hashes=False),
        # copilot_azure and azure_code deliberately absent
    }
    for stem, df in frames.items():
        df.to_parquet(d / f"{stem}.parquet", index=False)
    return frames


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="s1_selftest_"))
    data = out / "data"
    build(data)
    os.environ["AGENTGEN_S1_FIGS"] = str(out / "figs")
    os.environ["AGENTGEN_S1_TABLES"] = str(out / "tables")
    os.environ["AGENTGEN_S1_OUT"] = str(out / "out")
    import importlib
    from . import common
    importlib.reload(common)
    from . import cache, make_all, skew, structure, tables, timing
    for m in (structure, cache, timing, skew, tables, make_all):
        importlib.reload(m)
    res = make_all.main(["--data-dir", str(data)])
    figs = sorted(p.name for p in (out / "figs").glob("*.pdf"))
    print("OUT", out)
    print("figs", figs)
    print("notes", *res.notes, sep="\n  ")
    failed = [n for n in res.notes if "failed" in n]
    assert len(figs) == 5, figs
    assert not failed, failed
    print("SELFTEST OK")


if __name__ == "__main__":
    main()
