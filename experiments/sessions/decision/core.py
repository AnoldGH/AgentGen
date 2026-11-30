"""Configuration, data access, unit bookkeeping, policy-sweep engines and operator decisions.

Engines (both reproduce ``agentgen.cachesim.simulate`` exactly; ``validate.py`` checks it)
  * ``sweep`` dispatches on the frame: hash ids on every row -> ``_blocks`` (block level, one
    global pass in start-time order, a root and its children share blocks), else ``_chain``
    (closed form of the logical chain: call k reuses ``reuse_blocks`` of call k-1's prompt and
    adds fresh blocks; ``phi.prep`` supplies them).
  * One pass gives every TTL (a block's last refresh does not depend on the TTL) and every LRU
    capacity (per-capacity eviction pointer over shared request stamps; LRU is request-granular
    as in cachesim: the blocks touched by one request share a stamp and are evicted together).
  * Kernels are plain numpy. If numba happens to be installed they are replaced by compiled
    loops with identical results (``AGENTGEN_NUMBA=0`` disables that); numba is NOT required.

Quantities per policy
  hit        token-weighted hit ratio = sum(min(hit_blocks * 64, in_tokens)) / sum(in_tokens)
  miss       prefill tokens recomputed = sum(in_tokens) - hit tokens (share: 1 - hit)
  mem (TTL)  resident block-seconds: after every request END each of its blocks stays for
             min(time to the end of the next request that holds it, TTL), and TTL after the last
             one. Time while the request itself runs is not counted. Independent of the start
             schedule (a TTL cache has no contention). Reported as token-seconds held per
             prefill token served: 64 * block-seconds / sum(in_tokens).
  mem (LRU)  peak resident tokens = 64 * min(capacity, largest resident set reached).

Schedule: root i (roots sorted by id, then one seeded permutation) starts at the i-th point of a
seeded Poisson process of the stated rate; children keep their offset on the root's clock.
Every workload of a unit has the same number of roots and gets the SAME start-time vector.

Environment: ``AGENTGEN_DATA`` = directory of the processed parquet files (default
``data/processed`` under the repository root); ``AGENTGEN_DECISION_OUT`` = where unit files go
(default ``experiments/sessions/decision/out``).
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import agentgen  # noqa: F401  (sets MKL_THREADING_LAYER)
from agentgen.schema import read_parquet
from agentgen.sessions import phi
from experiments.sessions.evaluate import _COLS, root_ids, split_developers  # noqa: F401  (pure helpers, re-exported)

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BLOCK = 64
WORKLOADS = ["truth", "replay", "ours", "naive"]
LABEL = {"truth": "Real (held-out)", "replay": "Real traces replayed", "ours": "AgentGen (ours)",
         "naive": "Request-level generator"}
COLOR = {"truth": "#000000", "replay": "#8c8c8c", "ours": "#1f6fd1", "naive": "#d62728"}
SOURCES = {"tracelab": "TraceLab", "copilot_azure_sample": "Copilot-Azure", "weka_full": "Weka"}
PRICES = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])   # recomputed tokens per token-second held
TARGETS = (0.02, 0.05)                                    # hit ratio within this of the workload's unbounded
PRICE_REF = 1e-3
SLACK = 0.02


# ------------------------------------------------------------------------------ configuration
@dataclass
class Config:
    quick: bool = False
    ttls: np.ndarray = field(default_factory=lambda: np.array(
        [30, 45, 60, 90, 120, 180, 300, 450, 600, 900, 1200, 1800, 2700, 3600], dtype=float))
    ttls_fine: np.ndarray = field(default_factory=lambda: np.unique(np.round(np.geomspace(30, 3600, 41))))
    caps_tok: np.ndarray = field(default_factory=lambda: np.array([2.0 ** k * 1e6 for k in range(-6, 15)]))
    rates: dict = field(default_factory=lambda: {"1/min": 1 / 60.0, "6/min": 1 / 10.0})   # root starts per second
    splits_a: dict = field(default_factory=lambda: {"tracelab": 10, "copilot_azure_sample": 10, "weka_full": 10})
    max_roots: dict = field(default_factory=lambda: {"tracelab": None, "copilot_azure_sample": None, "weka_full": None})
    whatif_splits: int = 3
    sanity_splits: int = 10
    weka_c_splits: int = 3
    n_whatif: int = 3000
    whatif_seeds: tuple = (0, 1)

    @property
    def out(self) -> Path:
        base = Path(os.environ.get("AGENTGEN_DECISION_OUT", HERE / "out"))
        return base / "quick" if self.quick else base

    @property
    def figs(self) -> Path:
        return self.out / "figs" if self.quick else ROOT / "presentation" / "figs"

    @property
    def notes(self) -> Path:
        return self.out / "DECISION_NOTES.md" if self.quick else HERE / "DECISION_NOTES.md"


def config(quick: bool = False) -> Config:
    if not quick:
        return Config()
    return Config(quick=True, ttls=np.array([30, 60, 300, 900, 3600], dtype=float),
                  ttls_fine=np.unique(np.round(np.geomspace(30, 3600, 9))),
                  caps_tok=np.array([2.0 ** k * 1e6 for k in (-4, -2, 0, 2, 4, 6, 8)]),
                  splits_a={"tracelab": 2, "copilot_azure_sample": 2, "weka_full": 1},
                  max_roots={"tracelab": 800, "copilot_azure_sample": 1500, "weka_full": 120},
                  whatif_splits=1, sanity_splits=2, weka_c_splits=1, n_whatif=300, whatif_seeds=(0,))


# ------------------------------------------------------------------------------ data and units
def data_dir() -> Path:
    return Path(os.environ.get("AGENTGEN_DATA", ROOT / "data" / "processed"))


def load(source: str, max_roots: int | None = None) -> pd.DataFrame:
    """Processed trace (columns of ``evaluate.load``). ``max_roots``: seeded subsample of root sessions
    (children follow their root), the same for every unit."""
    import pyarrow.parquet as pq
    p = data_dir() / f"{source}.parquet"
    if not p.exists():
        raise SystemExit(f"{p} not found (set AGENTGEN_DATA to the directory of the processed parquet files)")
    have = set(pq.read_schema(p).names)
    df = read_parquet(p, columns=[c for c in _COLS if c in have])
    if max_roots:
        r = root_ids(df)
        keys = np.array(sorted(r.unique()), dtype=object)
        if len(keys) > max_roots:
            keep = set(np.random.default_rng(12345).choice(keys, max_roots, replace=False))
            df = df[r.isin(keep)].copy()
    return df


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (NaN if the platform offers no way to read it)."""
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 2 ** 20 if sys.platform == "darwin" else v / 1024.0
    except ImportError:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().peak_wset / 2 ** 20
    except Exception:
        return float("nan")


def write_unit(df: pd.DataFrame, path: Path, tic: float, **meta) -> None:
    """Atomic write of one unit's result (tmp name, then rename) with timing and memory columns."""
    df = df.copy()
    for c in df.columns:                           # list columns: arrays or None (a refused row has no curve)
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, (np.ndarray, list))).any():
            df[c] = df[c].map(lambda v: [float(x) for x in v] if isinstance(v, (np.ndarray, list)) else None)
    for k, v in meta.items():
        df[k] = v
    df["unit_seconds"] = time.time() - tic
    df["unit_peak_rss_mb"] = peak_rss_mb()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    print(f"wrote {path.as_posix()} "
          f"({len(df)} rows, {df['unit_seconds'].iloc[0] if len(df) else 0:.0f}s, peak {peak_rss_mb():.0f} MB)", flush=True)


def read_units(d: Path) -> tuple:
    """(concatenated frame or None, sorted list of split indices present) for ``d/split_<i>.parquet``."""
    files = sorted(d.glob("split_*.parquet"), key=lambda q: int(q.stem.split("_")[1])) if d.exists() else []
    if not files:
        return None, []
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True), [int(f.stem.split("_")[1]) for f in files]


# ------------------------------------------------------------------------------ schedule
def start_times(n: int, rate: float, seed: int = 0) -> np.ndarray:
    return np.cumsum(np.random.default_rng([seed, 7919]).exponential(1.0 / rate, n))


def _root_of(df: pd.DataFrame) -> np.ndarray:
    sid = df["session_id"].astype(object).to_numpy()
    if "parent_session_id" not in df:
        return sid
    child = df["parent_session_id"].notna().to_numpy(dtype=bool)
    par = df["parent_session_id"].astype(object).to_numpy()
    return np.where(child, par, sid)


def n_roots(df: pd.DataFrame) -> int:
    return int(pd.unique(_root_of(df)).size)


def _row_start(root: np.ndarray, starts: np.ndarray, seed: int) -> np.ndarray:
    """Start time of each row's root on the schedule."""
    keys = np.array(sorted(set(root)), dtype=object)
    if len(keys) > len(starts):
        raise ValueError(f"{len(keys)} roots but {len(starts)} start times")
    perm = np.random.default_rng([seed, 104729]).permutation(len(keys))
    pos = dict(zip(keys[perm], range(len(keys))))
    return starts[np.fromiter((pos[r] for r in root), dtype=np.int64, count=len(root))]


# ------------------------------------------------------------------------------ kernels (numpy)
def _evict(S, p, count, caps, i, peak):
    while True:
        m = (S > caps) & (p <= i)
        if not m.any():
            break
        c = np.flatnonzero(m)
        S[c] -= count[c, p[c]]
        p[c] += 1
    np.maximum(peak, S, out=peak)


def _lru_chain_np(sess, nb, rb, caps, nsess):
    m, nc = len(sess), len(caps)
    hit = np.zeros((nc, m), np.int64)
    count = np.zeros((nc, m + 1), np.int64)
    p = np.zeros(nc, np.int64)
    S = np.zeros(nc, np.int64)
    peak = np.zeros(nc, np.int64)
    prev = np.full(nsess, -1, np.int64)
    for i in range(m):
        s = sess[i]
        j = prev[s]
        n = nb[i]
        if j >= 0:
            alive = j >= p
            r = np.where(alive, rb[i], 0)
            hit[:, i] = r
            count[alive, j] -= rb[i]
            S += n - r
        else:
            S += n
        count[:, i] = n
        if (S > caps).any():
            _evict(S, p, count, caps, i, peak)
        else:
            np.maximum(peak, S, out=peak)
        prev[s] = i
    return hit, peak


def _block_pass_np(ids, offs, t_look, t_end, ttls, caps, nkeys):
    m, nt, nc = len(offs) - 1, len(ttls), len(caps)
    hit_t = np.zeros((nt + 1, m), np.int64)          # row nt = unbounded
    hit_c = np.zeros((nc, m), np.int64)
    last_t = np.full(nkeys, -np.inf)
    stamp = np.full(nkeys, -1, np.int64)
    count = np.zeros((nc, m + 1), np.int64)
    p = np.zeros(nc, np.int64)
    S = np.zeros(nc, np.int64)
    peak = np.zeros(nc, np.int64)
    sumd = np.zeros(nt + 1)
    cntd = np.zeros(nt + 1)
    for i in range(m):
        x = ids[offs[i]:offs[i + 1]]
        if len(x) == 0:
            continue
        # TTL / unbounded: leading run of blocks whose age is within the TTL
        M = np.maximum.accumulate(t_look[i] - last_t[x])          # inf from the first unseen block on
        hit_t[:nt, i] = np.searchsorted(M, ttls, side="right")
        hit_t[nt, i] = np.searchsorted(M, np.inf, side="left")
        # LRU: leading run of blocks whose stamp is still resident
        if nc:
            mn = np.minimum.accumulate(stamp[x])
            hit_c[:, i] = np.searchsorted(-mn, -p, side="right")
        # insert / refresh (each distinct block once)
        u = np.unique(x)
        lv = last_t[u]
        seen = lv > -np.inf
        if seen.any():
            d = np.maximum(t_end[i] - lv[seen], 0.0)
            q = np.searchsorted(ttls, d, side="left")
            sumd += np.bincount(q, weights=d, minlength=nt + 1)
            cntd += np.bincount(q, minlength=nt + 1)
        last_t[u] = np.maximum(lv, t_end[i])
        if nc:
            uo, cnt = np.unique(stamp[u], return_counts=True)
            for o, k in zip(uo, cnt):
                if o >= 0:
                    live = o >= p
                    count[live, o] -= k
                    S[~live] += k
                else:
                    S += k
            stamp[u] = i
            count[:, i] = len(u)
            _evict(S, p, count, caps, i, peak)
    nseen = int((last_t > -np.inf).sum())
    cum_s = np.cumsum(sumd)[:nt]                       # refreshes with d <= ttl_k (bins 0..k)
    cnt_gt = cntd.sum() - np.cumsum(cntd)[:nt]         # refreshes with d > ttl_k
    bs = cum_s + ttls * cnt_gt + ttls * nseen
    return hit_t, hit_c, peak, bs, nseen


_lru_chain, _block_pass = _lru_chain_np, _block_pass_np
KERNEL = "numpy"


def use_numba(on: bool = True) -> str:
    """Switch to the compiled kernels when numba is importable (identical results). Returns the kernel name."""
    global _lru_chain, _block_pass, KERNEL
    _lru_chain, _block_pass, KERNEL = _lru_chain_np, _block_pass_np, "numpy"
    if on:
        try:
            from . import _kernels_numba as kn
            _lru_chain, _block_pass, KERNEL = kn.lru_chain, kn.block_pass, "numba"
        except Exception:
            pass
    return KERNEL


use_numba(os.environ.get("AGENTGEN_NUMBA", "1") != "0")


# ------------------------------------------------------------------------------ engines
def _order(t_abs, sc, req):
    ts = pd.Series(t_abs).groupby(sc).cummax().to_numpy()
    return np.lexsort((req, sc, ts))


def _result(hit_t_blocks, hit_c_blocks, inn, bsz, ttls, caps_tok, bs, peak, extra):
    tot = float(inn.sum())
    ht = np.minimum(hit_t_blocks * bsz, inn).sum(axis=1) / tot
    out = {"ttls": np.asarray(ttls, float), "hit_ttl": ht[:-1], "hit_unbounded": float(ht[-1]),
           "mem_tok_s_per_tok": np.asarray(bs, float) * BLOCK / tot, "in_tokens": tot, "calls": int(len(inn))}
    if hit_c_blocks is not None:
        out.update({"caps_tok": np.asarray(caps_tok, float),
                    "hit_lru": np.minimum(hit_c_blocks * bsz, inn).sum(axis=1) / tot,
                    "peak_tok": np.asarray(peak, float) * BLOCK})
    out.update(extra)
    return out


def _chain(df, starts, ttls, caps_tok, seed):
    d = phi.prep(df)
    sc = d["_s"].to_numpy()
    inn = d["in_tokens"].to_numpy(float)
    nb = d["blocks"].to_numpy(float)
    rb = d["reuse_blocks"].to_numpy(float)
    idle = d["idle"].to_numpy(float)
    first = d["first"].to_numpy(bool)
    end = d["t_rel"].to_numpy(float) + d["_lat"].to_numpy(float)
    hit_t = np.zeros((len(ttls) + 1, len(d)))            # closed form of phi / cachesim synth="logical"
    for k, ttl in enumerate(ttls):
        hit_t[k] = np.where(idle <= ttl, rb, 0.0)
    hit_t[-1] = rb
    # block-seconds: reused blocks stay min(end_k - end_{k-1}, ttl); every distinct block one more ttl
    dend = np.where(first, 0.0, np.maximum(end - np.roll(end, 1), 0.0))
    fresh = float((nb - rb).sum())
    bs = np.array([(rb * np.minimum(dend, ttl)).sum() + ttl * fresh for ttl in ttls])
    hit_c = peak = None
    if starts is not None:
        t_abs = _row_start(d["session_id"].astype(object).to_numpy(), starts, seed) + d["t_rel"].to_numpy(float)
        o = _order(t_abs, sc, d["req_idx"].to_numpy())
        caps = np.floor(np.asarray(caps_tok) / BLOCK).astype(np.int64)
        h, peak = _lru_chain(sc[o].astype(np.int64), nb[o].astype(np.int64), rb[o].astype(np.int64), caps,
                             int(sc.max()) + 1)
        hit_c = np.zeros(h.shape)
        hit_c[:, o] = h
        peak = np.minimum(peak, caps)
    return _result(hit_t, hit_c, inn, float(BLOCK), ttls, caps_tok, bs, peak,
                   {"engine": "chain", "distinct_blocks": fresh, "sessions": int(first.sum())})


def flatten(df: pd.DataFrame):
    """(sorted frame, root per row, flat dense ids, offsets, number of keys): ids are made unique per ROOT."""
    d = df.sort_values(["session_id", "req_idx"], kind="stable")
    root = _root_of(d)
    rc = pd.factorize(root)[0]
    hv = d["hash_ids"].to_numpy()
    lens = np.fromiter((len(x) for x in hv), dtype=np.int64, count=len(hv))
    offs = np.concatenate([[0], np.cumsum(lens)])
    flat = np.empty(int(lens.sum()), np.int64)
    base = 0
    for _, idx in pd.Series(np.arange(len(d))).groupby(rc, sort=False).indices.items():
        idx = np.asarray(idx)
        if lens[idx].sum() == 0:
            continue
        cat = np.concatenate([np.asarray(hv[i], dtype=np.int64) for i in idx])
        u, inv = np.unique(cat, return_inverse=True)
        inv = inv + base
        base += len(u)
        pos = 0
        for i in idx:
            flat[offs[i]:offs[i + 1]] = inv[pos:pos + lens[i]]
            pos += lens[i]
    return d, root, flat, offs, base


def _blocks(df, starts, ttls, caps_tok, seed):
    d, root, flat, offs, nkeys = flatten(df)
    num = lambda c: pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    t = num("t_root_rel") if "t_root_rel" in d and not np.isnan(num("t_root_rel")).any() else num("t_rel")
    lat = np.nan_to_num(num("latency_s"), nan=0.0).clip(min=0) if "latency_s" in d else np.zeros(len(d))
    inn = num("in_tokens")
    bsz = np.nan_to_num(num("block_size"), nan=float(BLOCK)) if "block_size" in d else np.full(len(d), float(BLOCK))
    sc = pd.factorize(d["session_id"])[0]
    if starts is None:
        starts = np.arange(n_roots(d)) * 1e9             # roots far apart: no contention
        caps = np.zeros(0, np.int64)
    else:
        caps = np.floor(np.asarray(caps_tok) / BLOCK).astype(np.int64)
    t_abs = _row_start(root, starts, seed) + t
    o = _order(t_abs, sc, d["req_idx"].to_numpy())
    lens = np.diff(offs)
    offs_o = np.concatenate([[0], np.cumsum(lens[o])])
    ids_o = np.empty_like(flat)
    for j, i in enumerate(o):
        ids_o[offs_o[j]:offs_o[j + 1]] = flat[offs[i]:offs[i + 1]]
    del flat
    ht, hc, peak, bs, nseen = _block_pass(ids_o, offs_o, t_abs[o], (t_abs + lat)[o], np.asarray(ttls, float), caps, nkeys)
    hit_t = np.zeros(ht.shape)
    hit_t[:, o] = ht
    hit_c = None
    if len(caps):
        hit_c = np.zeros(hc.shape)
        hit_c[:, o] = hc
        peak = np.minimum(peak, caps)
    return _result(hit_t, hit_c, inn, bsz, ttls, caps_tok, bs, peak,
                   {"engine": "blocks", "distinct_blocks": float(nseen), "sessions": int(d["session_id"].nunique())})


def sweep(df: pd.DataFrame, ttls, caps_tok=None, rate: float | None = None, n_starts: int | None = None,
          seed: int = 0) -> dict:
    """All TTLs (+ unbounded) and, when ``rate`` is given, all LRU capacities on the common schedule."""
    df = phi._as_frame(df)
    starts = None if rate is None else start_times(n_starts or n_roots(df), rate, seed)
    if phi._has_hashes(df):
        return _blocks(df, starts, ttls, caps_tok, seed)
    return _chain(df, starts, ttls, caps_tok, seed)


# ------------------------------------------------------------------------------ long format
def to_long(res: dict) -> pd.DataFrame:
    """``res``: workload -> {"ttl": sweep, rate name -> sweep with LRU}. One row per workload x policy point.
    policy "ttl" (x = seconds, inf = unbounded; mem = token-seconds held per prefill token) or
    "lru@<rate>" (x = capacity in tokens; mem = peak resident tokens)."""
    rows = []
    for w, R in res.items():
        t = R["ttl"]
        meta = {"workload": w, "sessions": t["sessions"], "calls": t["calls"], "in_tokens": t["in_tokens"],
                "engine": t["engine"], "distinct_blocks": t["distinct_blocks"]}
        for x, h, m in zip(t["ttls"], t["hit_ttl"], t["mem_tok_s_per_tok"]):
            rows.append({**meta, "policy": "ttl", "x": x, "hit": h, "mem": m})
        rows.append({**meta, "policy": "ttl", "x": np.inf, "hit": t["hit_unbounded"], "mem": np.nan})
        for rate, r in R.items():
            if rate == "ttl":
                continue
            for x, h, m in zip(r["caps_tok"], r["hit_lru"], r["peak_tok"]):
                rows.append({**meta, "policy": f"lru@{rate}", "x": x, "hit": h, "mem": m})
    return pd.DataFrame(rows)


def from_long(df: pd.DataFrame) -> dict:
    """Inverse of ``to_long`` for one unit (enough of it for ``decisions``)."""
    res = {}
    for w, g in df.groupby("workload", sort=False):
        t = g[g["policy"] == "ttl"].sort_values("x")
        fin = t[np.isfinite(t["x"])]
        unb = float(t.loc[~np.isfinite(t["x"]), "hit"].iloc[0])
        R = {"ttl": {"ttls": fin["x"].to_numpy(float), "hit_ttl": fin["hit"].to_numpy(float), "hit_unbounded": unb,
                     "mem_tok_s_per_tok": fin["mem"].to_numpy(float)}}
        for pol, r in g[g["policy"] != "ttl"].groupby("policy", sort=False):
            r = r.sort_values("x")
            R[pol.split("@", 1)[1]] = {"caps_tok": r["x"].to_numpy(float), "hit_lru": r["hit"].to_numpy(float),
                                       "peak_tok": r["mem"].to_numpy(float), "hit_unbounded": unb}
        res[w] = R
    return res


# ------------------------------------------------------------------------------ decisions
def ttl_label(v) -> str:
    if v != v:
        return "-"
    if np.isinf(v):
        return ">1h"
    return f"{v / 60:.3g}m" if v >= 60 else f"{v:.3g}s"


def cap_label(v) -> str:
    if v != v:
        return "-"
    if np.isinf(v):
        return ">grid"
    return f"{v / 1e6:.3g}M" if v < 1e9 else f"{v / 1e9:.3g}G"


def choose_ttl_target(r: dict, slack: float) -> float:
    """(a) shortest TTL whose hit ratio is within ``slack`` of the workload's own unbounded hit ratio
    (inf: no TTL of the grid reaches it)."""
    ok = r["hit_ttl"] >= r["hit_unbounded"] - slack
    return float(r["ttls"][np.argmax(ok)]) if ok.any() else np.inf


def cost_curve(r: dict, price: float) -> np.ndarray:
    """(b) per prefill token: recomputed share + price * token-seconds held (finite TTLs only)."""
    return (1.0 - r["hit_ttl"]) + price * r["mem_tok_s_per_tok"]


def choose_ttl_cost(r: dict, price: float) -> float:
    return float(r["ttls"][np.argmin(cost_curve(r, price))])


def choose_capacity(r: dict, slack: float) -> float:
    """(c) smallest capacity whose LRU hit ratio is within ``slack`` of the workload's unbounded hit ratio."""
    ok = r["hit_lru"] >= r["hit_unbounded"] - slack
    return float(r["caps_tok"][np.argmax(ok)]) if ok.any() else np.inf


def _at(grid, values, x, beyond):
    if np.isinf(x):
        return beyond
    return float(values[int(np.argmin(np.abs(grid - x)))])


def _log2(c, own):
    return float(np.log2(c / own)) if np.isfinite(c) and np.isfinite(own) else np.nan


def decisions(res: dict, truth: str = "truth") -> list:
    """Chosen setting per workload and what that choice does on the ``truth`` workload.

    (a) ``shortfall``: hit-ratio points by which truth misses ITS target at the chosen TTL;
        ``over_mem``: memory held on truth at the chosen TTL relative to truth's own choice, minus 1.
    (b) ``regret``: truth's cost at the chosen TTL over truth's minimum cost, minus 1.
    (c) ``shortfall`` as in (a); ``log2_ratio``: log2(chosen capacity / truth's own choice).
    """
    rows = []
    T = res[truth]["ttl"]
    for slack in TARGETS:
        own = choose_ttl_target(T, slack)
        mem_own = _at(T["ttls"], T["mem_tok_s_per_tok"], own, np.nan)
        for w, R in res.items():
            c = choose_ttl_target(R["ttl"], slack)
            h = _at(T["ttls"], T["hit_ttl"], c, T["hit_unbounded"])
            rows.append({"decision": "a_ttl_target", "param": slack, "rate": "", "workload": w, "chosen": c,
                         "truth_choice": own, "truth_value": h, "shortfall": max(0.0, (T["hit_unbounded"] - slack) - h),
                         "regret": np.nan, "log2_ratio": _log2(c, own),
                         "over_mem": _at(T["ttls"], T["mem_tok_s_per_tok"], c, np.nan) / mem_own - 1.0,
                         "same": float(c == own)})
    for price in PRICES:
        cc = cost_curve(T, price)
        own = float(T["ttls"][np.argmin(cc)])
        for w, R in res.items():
            c = choose_ttl_cost(R["ttl"], price)
            v = _at(T["ttls"], cc, c, np.nan)
            rows.append({"decision": "b_ttl_cost", "param": price, "rate": "", "workload": w, "chosen": c,
                         "truth_choice": own, "truth_value": v, "shortfall": np.nan, "regret": v / cc.min() - 1.0,
                         "log2_ratio": _log2(c, own), "over_mem": np.nan, "same": float(c == own)})
    for rate in [k for k in res[truth] if k != "ttl"]:
        Tr = res[truth][rate]
        for slack in TARGETS:
            own = choose_capacity(Tr, slack)
            for w, R in res.items():
                if rate not in R:
                    continue
                c = choose_capacity(R[rate], slack)
                h = _at(Tr["caps_tok"], Tr["hit_lru"], c, Tr["hit_unbounded"])
                rows.append({"decision": "c_capacity", "param": slack, "rate": rate, "workload": w, "chosen": c,
                             "truth_choice": own, "truth_value": h,
                             "shortfall": max(0.0, (Tr["hit_unbounded"] - slack) - h), "regret": np.nan,
                             "log2_ratio": _log2(c, own), "over_mem": np.nan, "same": float(c == own)})
    return rows
