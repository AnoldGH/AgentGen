"""Check the sweep engines against ``agentgen.cachesim`` (the project's simulator).

    python -m experiments.sessions.decision.validate [--quick]

1. chain engine vs cachesim (synth="logical", scope="global") on a TraceLab sample: unbounded,
   three TTLs, three LRU capacities on the common schedule.
2. block engine vs the chain engine on the same sample with materialised synthesized ids
   (hit ratios AND memory: the two block-second formulas and the LRU peaks must agree).
3. block engine vs cachesim on Weka roots (real hash ids, children share the root's cache).
Every check runs with the numpy kernels and, if numba is installed, with the compiled ones.
Writes ``<out>/validate.csv``; exits non-zero if any difference exceeds 1e-9.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from agentgen import cachesim
from agentgen.sessions import phi

from . import core

TTLS = np.array([60.0, 300.0, 3600.0])
RATE = 1 / 60.0


def _cs(d, **kw):
    return cachesim.token_weighted_hit_ratio(cachesim.simulate(d, block_size=64, **kw))


def check_chain(kernels, n_sessions=300, seed=0):
    df = core.load("tracelab")
    sizes = df.groupby("session_id").size()
    ids = np.array(sorted(sizes[sizes <= 400].index), dtype=object)
    keep = np.random.default_rng(seed).choice(ids, n_sessions, replace=False)
    df = df[df["session_id"].isin(set(keep))].copy()
    d = phi.prep(df)
    d = d.assign(new_tokens=d["new_reported"]) if "new_reported" in d else d
    starts = core.start_times(n_sessions, RATE, seed)
    d["t_abs"] = core._row_start(d["session_id"].astype(object).to_numpy(), starts, seed) + d["t_rel"].to_numpy(float)
    total_tok = float(d["in_tokens"].sum())
    caps = np.array([total_tok / 300, total_tok / 60, total_tok / 10])
    ref = {"unbounded": _cs(d, mode="infinite", scope="global", synth="logical")}
    for ttl in TTLS:
        ref[f"ttl {ttl:g}s"] = _cs(d, mode="ttl", ttl_s=ttl, scope="global", synth="logical")
    for c in caps:
        ref[f"lru {c / 1e6:.1f}M tok"] = _cs(d, mode="lru", capacity_blocks=int(c // 64), scope="global", synth="logical")
    h = cachesim.synthesize_hash_ids(d.drop(columns=[c for c in ("hash_ids", "block_size") if c in d]), "logical", 64)
    rows = []
    for kern in kernels:
        core.use_numba(kern == "numba")
        r = core.sweep(df, TTLS, caps, RATE, seed=seed)
        rb = core.sweep(h, TTLS, caps, RATE, seed=seed)
        for name, R, other in (("chain vs cachesim", r, None), ("blocks vs chain", rb, r)):
            get = (lambda k: ref[k]) if other is None else None
            rows.append((name, kern, "unbounded", R["hit_unbounded"], ref["unbounded"] if other is None else other["hit_unbounded"]))
            for k, ttl in enumerate(TTLS):
                rows.append((name, kern, f"ttl {ttl:g}s", R["hit_ttl"][k], get(f"ttl {ttl:g}s") if get else other["hit_ttl"][k]))
                if other is not None:
                    rows.append((name, kern, f"memory ttl {ttl:g}s (ratio)", R["mem_tok_s_per_tok"][k] / other["mem_tok_s_per_tok"][k], 1.0))
            for k, c in enumerate(caps):
                key = f"lru {c / 1e6:.1f}M tok"
                rows.append((name, kern, key, R["hit_lru"][k], get(key) if get else other["hit_lru"][k]))
                if other is not None:
                    rows.append((name, kern, f"peak {key} (ratio)", R["peak_tok"][k] / other["peak_tok"][k], 1.0))
    return rows


def check_blocks(kernels, n_roots=30, seed=0):
    df = core.load("weka_full")
    root = core._root_of(df)
    calls = pd.Series(root).value_counts()
    small = np.array(sorted(calls[calls <= 400].index), dtype=object)
    keep = set(np.random.default_rng(seed).choice(small, n_roots, replace=False))
    df = df[np.array([r in keep for r in root])].copy()
    d, root, flat, offs, _ = core.flatten(df)
    d = d.copy()
    d["hash_ids"] = pd.Series([flat[offs[i]:offs[i + 1]] for i in range(len(d))], index=d.index, dtype=object)
    starts = core.start_times(n_roots, RATE, seed)
    d["t_abs"] = core._row_start(root, starts, seed) + pd.to_numeric(d["t_root_rel"]).to_numpy(float)
    total_tok = float(d["in_tokens"].sum())
    caps = np.array([total_tok / 300, total_tok / 60, total_tok / 10])
    ref = {"unbounded": _cs(d, mode="infinite", scope="global")}
    for ttl in TTLS:
        ref[f"ttl {ttl:g}s"] = _cs(d, mode="ttl", ttl_s=ttl, scope="global")
    for c in caps:
        ref[f"lru {c / 1e6:.1f}M tok"] = _cs(d, mode="lru", capacity_blocks=int(c // 64), scope="global")
    rows = []
    for kern in kernels:
        core.use_numba(kern == "numba")
        r = core.sweep(df, TTLS, caps, RATE, seed=seed)
        name = "blocks vs cachesim (Weka)"
        rows.append((name, kern, "unbounded", r["hit_unbounded"], ref["unbounded"]))
        rows += [(name, kern, f"ttl {ttl:g}s", r["hit_ttl"][k], ref[f"ttl {ttl:g}s"]) for k, ttl in enumerate(TTLS)]
        rows += [(name, kern, f"lru {c / 1e6:.1f}M tok", r["hit_lru"][k], ref[f"lru {c / 1e6:.1f}M tok"]) for k, c in enumerate(caps)]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    cfg = core.config(a.quick)
    default = core.KERNEL
    kernels = ["numpy"] + (["numba"] if core.use_numba(True) == "numba" else [])
    rows = check_chain(kernels, 120 if a.quick else 300) + check_blocks(kernels, 15 if a.quick else 30)
    core.use_numba(default == "numba")
    t = pd.DataFrame(rows, columns=["check", "kernel", "policy", "engine", "reference"])
    t["abs_diff"] = (t["engine"] - t["reference"]).abs()
    cfg.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(cfg.out / "validate.csv", index=False)
    print(t.to_string(float_format=lambda v: f"{v:.6f}"))
    worst = float(t["abs_diff"].max())
    print(f"\nkernels checked: {', '.join(kernels)}; max abs difference: {worst:.2e}")
    if worst > 1e-9:
        sys.exit("validation FAILED")
    return t


if __name__ == "__main__":
    main()
