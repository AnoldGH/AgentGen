"""Shared pieces of the enrichment experiment (ENRICH_NOTES.md): data, cache, pools, workloads, scores.

Populations
  copilot   pools are drawn from ``copilot_azure_sample`` (27,324 sessions: the release's sessions
            whose blake2b(session_id) mod 10 == 0). The TRUTH is ``truth_n`` sessions drawn at random
            from the other 90% of the full release; a second disjoint set of ``ref_n`` such sessions
            (REF) provides "fresh real sessions" (what a workload of N new real sessions gives).
  tracelab  developer split of ``evaluate.split_developers`` (70/30, split seeds 0..2): truth = the
            held-out developers, pools = all sessions of d training developers.

Cache rule (safe when many units start at once). Only ``prepare`` writes under <out>/cache; units
read it and fail with a clear message when it is missing. Every file is written to a temporary
name and renamed, so a reader never sees a half file.

Workloads of N sessions built from a pool
  replay    ``phi.anchor_replay``: pool sessions resampled with replacement
  ours      ``generate.fit(pool)`` + ``generate_sessions`` (skeleton generator, default settings)
  ours_h05  the same fitted generator sampled with bandwidth h = 0.5 (default 1.5)
  naive     ``phi.anchor_bad``: i.i.d. per-request draws from the pool's calls
  mix       every pool session once + (N - n) generated (n >= N: N pool sessions, none generated)
  mix50     N/2 pool sessions resampled with replacement + N/2 generated

Randomness. Every draw uses a seed derived from the unit's indices by ``sseed`` (a
``numpy.random.SeedSequence`` over the integers), so a unit gives the same result wherever and
whenever it runs, and pools with the same indices are the same sessions in B1, B2 and B3.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import agentgen  # noqa: F401  (MKL_THREADING_LAYER before numpy-heavy work)
from agentgen.schema import read_parquet
from agentgen.sessions import phi
from agentgen.sessions.generate import fit, generate_sessions
from agentgen.sessions.types import to_unified

from .. import evaluate as ev
from . import config as K

TAIL_COLS = {"calls": "calls", "duration_s": "duration_s", "max_prompt": "max_prompt", "kv": "kv_blocks_ttl5"}
TAIL_Q = (95, 99)
SCHED_SEED = 4242
SCHED_TTL_S = 300.0
META = ["source", "split", "n", "n_label", "pool", "seed"]

# presentation convention
COLORS = {"real": "#000000", "replay": "#8c8c8c", "ours": "#1f77b4", "naive": "#d62728", "mix": "#2ca02c"}
LABELS = {"real": "Real (held-out)", "replay": "Real traces replayed", "ours": "AgentGen (ours)",
          "naive": "Request-level generator", "mix": "Real + AgentGen"}

# stream ids of ``sseed``
S_POOL, S_REPLAY, S_NAIVE, S_GEN, S_MIX, S_REF, S_CUT, S_CAP, S_COVER, S_TARGET, S_GEN_H = range(1, 12)


def sseed(*idx) -> int:
    """A 32-bit seed that depends on the given integers only."""
    return int(np.random.SeedSequence([int(i) for i in idx]).generate_state(1)[0])


def rng_of(*idx) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(i) for i in idx]))


# ----------------------------------------------------------------------------------- files
def atomic(path: Path, write) -> None:
    """``write(tmp_path)`` then rename onto ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (NaN when the platform offers no cheap way)."""
    try:
        import resource
        import sys
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2 ** 20 if sys.platform == "darwin" else r / 1024.0
    except ImportError:
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 2 ** 20
        except Exception:
            return float("nan")


def rows(meta: dict, method: str, e: dict, note: str = "") -> list:
    return [{**meta, "method": method, "metric": k, "value": v, "note": note} for k, v in e.items()]


def run_unit(path: Path, force: bool, fn, log=print, wide: bool = False) -> bool:
    """Run one unit: ``fn()`` returns its rows; they are written to ``path`` (CSV) atomically with
    the unit's wall time and peak memory. Returns False when the result file already exists."""
    path = Path(path)
    if path.exists() and not force:
        log(f"[skip] {path} exists")
        return False
    warnings.filterwarnings("ignore")
    tic = time.time()
    out = fn()
    res = {"t_unit_s": time.time() - tic, "peak_rss_mb": peak_rss_mb()}
    if wide:                                              # one row per record: resources as columns
        out = [{**r, **res} for r in out]
    else:
        meta = {k: out[0].get(k) for k in META} if out else {}
        out = out + rows({**meta, "seed": -1}, "unit", res)
    atomic(path, lambda p: pd.DataFrame(out).to_csv(p, index=False))
    log(f"[done] {path} ({time.time() - tic:.0f}s, peak {peak_rss_mb():.0f} MB)")
    return True


def err_text() -> str:
    return traceback.format_exc(limit=5).strip().replace("\n", " | ")[-600:]


# ------------------------------------------------------------------------------------ data
def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True)


def data_file(key: str) -> Path:
    p = K.DATA / K.FILES[key]
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing (data directory: AGENTGEN_DATA or <repo>/data/processed)")
    return p


def load_source(key: str) -> pd.DataFrame:
    """A processed trace with the columns of ``evaluate._COLS`` it has (as ``evaluate.load``, but
    from the overridable data directory)."""
    import pyarrow.parquet as pq
    p = data_file(key)
    have = set(pq.read_schema(p).names)
    return read_parquet(p, columns=[c for c in ev._COLS if c in have])


class Frame:
    """A sorted per-request frame with direct access to the rows of a session."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        sid = df["session_id"].to_numpy()
        first = np.ones(len(sid), bool)
        first[1:] = sid[1:] != sid[:-1]
        self.starts = np.flatnonzero(first)
        self.ends = np.append(self.starts[1:], len(sid))
        self.ids = sid[self.starts]
        self.client = df["client_id"].to_numpy()[self.starts] if "client_id" in df else None

    def __len__(self):
        return len(self.ids)

    def take(self, idx) -> pd.DataFrame:
        idx = np.asarray(idx)
        rows_ = np.concatenate([np.arange(self.starts[i], self.ends[i]) for i in idx]) if len(idx) else np.zeros(0, int)
        return self.df.iloc[rows_].reset_index(drop=True)


# ----------------------------------------------------------------------------------- cache
def cache_dir(quick: bool) -> Path:
    return K.out_dir(quick) / "cache"


def cache_file(quick: bool, name: str) -> Path:
    return cache_dir(quick) / name


def _need(p: Path) -> Path:
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run `python -m experiments.sessions.enrich.prepare` first "
                                f"(units never write the cache)")
    return p


def cut_copilot(cfg: dict) -> dict:
    """TRUTH and REF frames: random sessions of the full release that are not in the 10% sample."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    p = data_file("copilot_full")
    samp = set(pq.read_table(data_file("copilot_pool"), columns=["session_id"])["session_id"].unique().to_pylist())
    ids = np.array(sorted(set(pq.read_table(p, columns=["session_id"])["session_id"].unique().to_pylist()) - samp), dtype=object)
    pick = rng_of(S_CUT).permutation(len(ids))[:cfg["truth_n"] + cfg["ref_n"]]
    sets = {"truth": ids[pick[:cfg["truth_n"]]], "ref": ids[pick[cfg["truth_n"]:]]}
    f = pq.ParquetFile(p)
    have = set(f.schema_arrow.names)
    cols = [c for c in ev._COLS if c in have]
    parts = {k: [] for k in sets}
    vs = {k: pa.array(list(v)) for k, v in sets.items()}
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=cols)
        for k in sets:
            parts[k].append(t.filter(pc.is_in(t["session_id"], value_set=vs[k])))
    return {k: pa.concat_tables(v) for k, v in parts.items()}


def load_cached_frame(quick: bool, name: str) -> pd.DataFrame:
    return _sorted(read_parquet(_need(cache_file(quick, f"{name}.parquet"))))


def load_pickle(quick: bool, name: str):
    with open(_need(cache_file(quick, name)), "rb") as fh:
        return pickle.load(fh)


def truth_summary(quick: bool, source: str, split: int) -> dict:
    """``phi.summarize`` of the held-out set (written by ``prepare``)."""
    return load_pickle(quick, f"summary_{source}_s{split}.pkl")


# ----------------------------------------------------------------------------------- pools
_G: dict = {}


def pool_universe(cfg: dict, source: str, split: int) -> Frame:
    """The sessions pools are drawn from (cached in the process)."""
    key = (cfg["name"], source, split)
    if key not in _G:
        if source == "copilot":
            F = Frame(_sorted(load_source("copilot_pool")))
            if cfg["pool_cap"] and cfg["pool_cap"] < len(F):
                F = Frame(F.take(np.sort(rng_of(S_CAP).choice(len(F), cfg["pool_cap"], replace=False))))
        else:
            train, _ = ev.split_developers(load_source("tracelab"), split)
            F = Frame(_sorted(train))
        _G[key] = F
    return _G[key]


def draw_pool(cfg: dict, source: str, split: int, n, pool: int) -> tuple:
    """(pool frame, numeric pool size). ``n``: sessions (copilot) or developers (tracelab), or "all"."""
    P = pool_universe(cfg, source, split)
    r = rng_of(S_POOL, K.SOURCE_CODE[source], split, 0 if n == "all" else n, pool)
    if source == "copilot":
        if n == "all" or n >= len(P):
            return P.df, len(P)
        return P.take(r.choice(len(P), n, replace=False)), n
    devs = np.array(sorted(set(P.client)))
    if n == "all" or n >= len(devs):
        return P.df, len(devs)
    pick = set(r.choice(devs, n, replace=False))
    return P.take(np.flatnonzero(np.fromiter((c in pick for c in P.client), bool, len(P)))), n


def unit_meta(cfg: dict, source: str, split: int, n, pool: int, n_num=None) -> dict:
    return {"source": source, "split": split, "n": n_num, "n_label": K.nlabel(n), "pool": pool, "seed": 0}


def unit_ids(source: str, split: int, n, pool: int) -> tuple:
    """Integers identifying a unit's pool, for ``sseed``."""
    return K.SOURCE_CODE[source], split, 0 if n == "all" else int(n), pool


# -------------------------------------------------------------------------------- workloads
def wl_replay(pool: pd.DataFrame, N: int, seed: int) -> pd.DataFrame:
    return phi.anchor_replay(pool, N, seed)


def wl_naive(pool: pd.DataFrame, N: int, seed: int) -> pd.DataFrame:
    return phi.anchor_bad(pool, N, seed)


def wl_generate(model, N: int, seed: int, h: float | None = None, tag: str = "gen") -> pd.DataFrame:
    """N generated sessions (in generation order; ids ``<tag><batch>-<seed>-<i>``)."""
    out = []
    for j, a in enumerate(range(0, N, 2000)):          # in batches: Session objects are heavy
        ss = generate_sessions(model, min(2000, N - a), seed=sseed(seed, j), tag=f"{tag}{j}", h=h)
        out.append(to_unified(ss, validate=False))
    return pd.concat(out, ignore_index=True)


def fit_model(pool: pd.DataFrame) -> tuple:
    """(model or None, info dict, note). A pool the generator cannot be fitted on gives
    (None, {"fit_failed": 1}, the error) instead of an exception."""
    tic = time.time()
    try:
        model = fit(pool)
        return model, {"t_fit": time.time() - tic, "fit_failed": 0.0, **model_diag(model)}, ""
    except Exception:
        return None, {"t_fit": time.time() - tic, "fit_failed": 1.0}, err_text()


def first_sessions(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """The first ``k`` sessions of a frame, in order of appearance."""
    sid = df["session_id"].to_numpy()
    keep = set(pd.unique(sid)[:k])
    return df[np.fromiter((s in keep for s in sid), bool, len(sid))]


def wl_mix(pool: pd.DataFrame, ours: pd.DataFrame, N: int, seed: int) -> pd.DataFrame:
    """Every pool session once + the first N - n generated sessions (n >= N: N pool sessions drawn
    without replacement)."""
    P = Frame(_sorted(pool))
    n = len(P)
    if n >= N:
        return P.take(np.random.default_rng(seed).choice(n, N, replace=False))
    return pd.concat([P.df, first_sessions(ours, N - n)], ignore_index=True)


def wl_mix50(pool: pd.DataFrame, ours: pd.DataFrame, N: int, seed: int) -> pd.DataFrame:
    """N // 2 pool sessions resampled with replacement + N - N // 2 generated sessions."""
    return pd.concat([wl_replay(pool, N // 2, seed), first_sessions(ours, N - N // 2)], ignore_index=True)


def model_diag(model) -> dict:
    """What the fitted generator fell back to (small pools): sampler strata and neighbourhoods,
    residual tables of the call model that were pooled because a stratum had < 200 values."""
    s = model.sampler
    nv = (s.nbr >= 0).sum(1)
    out = {"diag_strata": float(len(np.unique(s.stratum))), "diag_nbr_median": float(np.median(nv)),
           "diag_donors_lt_k": float((nv < s.k).mean()), "diag_donors_alone": float((nv == 0).mean())}
    rec = getattr(model.calls, "record", None) or {}
    for name in ("new_tokens", "out_tokens", "tool_wait", "human_pause"):
        st = (rec.get(name) or {}).get("strata") or {}
        fb = [str(v.get("fallback", "")) for v in st.values() if isinstance(v, dict)]
        if fb:
            out[f"diag_pooled_{name}"] = float(np.mean([bool(x) for x in fb]))
            out[f"diag_pooled_all_{name}"] = float(np.mean(["all strata" in x for x in fb]))
    return out


# ---------------------------------------------------------------------------------- scoring
def tails(S: dict) -> dict:
    """Tail quantities of a summary: 95th / 99th percentile over sessions of calls, duration, largest
    prompt and cache footprint (distinct resident 64-token blocks x seconds under a 5-min TTL), plus
    the session mean and the largest session."""
    f, r = S["feats"], S["roots"]
    out = {}
    for name, col in TAIL_COLS.items():
        v = (r[col] if col in r else f[col]).to_numpy(float)
        v = v[~np.isnan(v)]
        for q in TAIL_Q:
            out[f"p{q}_{name}"] = float(np.percentile(v, q)) if len(v) else np.nan
        out[f"mean_{name}"] = float(v.mean()) if len(v) else np.nan
        out[f"max_{name}"] = float(v.max()) if len(v) else np.nan
    return out


def session_signatures(df: pd.DataFrame) -> list:
    """One signature per session, in order of first appearance: two sessions are the same when
    their sequences of (in_tokens, out_tokens) are identical."""
    sid = df["session_id"].to_numpy()
    code = pd.factorize(sid)[0]
    o = np.lexsort((pd.to_numeric(df["req_idx"], errors="coerce").to_numpy(float), code))
    code = code[o]
    a = np.ascontiguousarray(np.column_stack([pd.to_numeric(df["in_tokens"], errors="coerce").fillna(-1).to_numpy(np.int64)[o],
                                              pd.to_numeric(df["out_tokens"], errors="coerce").fillna(-1).to_numpy(np.int64)[o]]))
    first = np.ones(len(code), bool)
    first[1:] = code[1:] != code[:-1]
    starts = np.flatnonzero(first)
    ends = np.append(starts[1:], len(code))
    return [hashlib.blake2b(a[s:e].tobytes(), digest_size=12).digest() for s, e in zip(starts, ends)]


def duplicates(df: pd.DataFrame) -> dict:
    sig = session_signatures(df)
    return {"n_sessions": float(len(sig)), "n_distinct": float(len(set(sig))), "dup_share": 1.0 - len(set(sig)) / max(len(sig), 1)}


def _wquantile(level, w, q):
    o = np.argsort(level, kind="stable")
    c = np.cumsum(w[o])
    return float(level[o][min(np.searchsorted(c, q * c[-1]), len(o) - 1)])


def downstream(df: pd.DataFrame, interarrival_s: float, seed: int = SCHED_SEED, ttl_s: float = SCHED_TTL_S) -> dict:
    """Capacity numbers of a workload on the canonical start schedule: sessions in a seeded random
    order, Poisson starts with the given mean inter-arrival (the SAME start times for every
    workload of the same size), calls at their recorded offsets.

    inflight_p99 / inflight_mean   time-weighted 99th percentile / mean of the number of calls being served
    cache_peak / cache_mean        peak / mean of resident prompt tokens when each session keeps the
                                   prompt of its latest call from that call's start until its next
                                   call starts or ``ttl_s`` after the call ends, whichever is first
    All four over the window [T/4, T], T = last session start.
    """
    code, uniq = pd.factorize(df["session_id"].to_numpy())
    o = np.lexsort((pd.to_numeric(df["req_idx"], errors="coerce").to_numpy(float), code))
    code = code[o]
    n = len(uniq)
    starts = np.cumsum(rng_of(seed, 0).exponential(interarrival_s, n))
    perm = rng_of(seed, 1).permutation(n)
    t = starts[perm][code] + pd.to_numeric(df["t_rel"], errors="coerce").to_numpy(float)[o]
    lat = np.nan_to_num(pd.to_numeric(df["latency_s"], errors="coerce").to_numpy(float)[o], nan=0.0).clip(min=0)
    end = t + lat
    size = pd.to_numeric(df["in_tokens"], errors="coerce").to_numpy(float)[o]
    last = np.ones(len(code), bool)
    last[:-1] = code[1:] != code[:-1]
    nxt = np.where(last, np.inf, np.roll(t, -1))
    rel = np.maximum(np.minimum(nxt, end + ttl_s), t)
    T1 = float(starts[-1])
    T0 = 0.25 * T1

    def sweep(a, b, w):
        tt = np.concatenate([a, b])
        dv = np.concatenate([w, -w])
        oo = np.lexsort((dv, tt))
        tt, lvl = tt[oo], np.cumsum(dv[oo])
        seg = np.diff(np.clip(np.append(tt, T1), T0, T1))
        m = seg > 0
        return lvl[m], seg[m]
    nan = {"inflight_p99": np.nan, "inflight_mean": np.nan, "cache_peak": np.nan, "cache_mean": np.nan}
    lv, w = sweep(t, end, np.ones(len(t)))
    if not len(lv):
        return nan
    out = {"inflight_p99": _wquantile(lv, w, 0.99), "inflight_mean": float((lv * w).sum() / w.sum())}
    lv, w = sweep(t, rel, size)
    out["cache_peak"] = float(lv.max())
    out["cache_mean"] = float((lv * w).sum() / w.sum())
    return out


def score(df: pd.DataFrame, R: dict, cfg: dict, source: str, pool_feats: pd.DataFrame | None = None) -> dict:
    """Metric dict of one workload against the truth summary ``R``: every ``phi.compare_summaries``
    error (LRU excluded), raw tail quantities (``tv_*``), raw scalars (``sv_*``), duplicates
    (``dup_*``), downstream numbers (``ds_*``) and novelty against the pool (``novelty_*``)."""
    S = phi.summarize(df, engine="closed", lru=False)
    e = {k: v for k, v in phi.compare_summaries(R, S).items() if v == v}
    e.update(raw_values(S))
    e.update({f"dup_{k}": v for k, v in duplicates(df).items()})
    e.update({f"ds_{k}": v for k, v in downstream(df, cfg["interarrival_s"][source]).items()})
    if pool_feats is not None and len(pool_feats) >= 2:
        try:
            e.update(phi.novelty(pool_feats, S["feats"], R["feats"].iloc[:cfg["novelty_truth"]]))
        except Exception:
            pass
    return e


def raw_values(S: dict) -> dict:
    e = {f"tv_{k}": v for k, v in tails(S).items()}
    for k in ("hit_unbounded", "hit_ttl1", "hit_ttl5", "hit_ttl10", "hit_ttl60", "top5_share", "compaction_share"):
        e[f"sv_{k}"] = float(S["scalars"][k])
    return e


def attempt(out: list, meta: dict, method: str, fn, scorer):
    """Build a workload with ``fn`` and score it; a failure becomes a ``FAILED`` row with the error."""
    tic = time.time()
    try:
        df = fn()
        e = scorer(df)
        e["t_method_s"] = time.time() - tic
        out.extend(rows(meta, method, e))
        return df
    except Exception:
        out.extend(rows(meta, method, {"FAILED": 1.0}, err_text()))
        return None


def write_json(path: Path, obj) -> None:
    atomic(path, lambda p: Path(p).write_text(json.dumps(obj, indent=1), encoding="utf-8"))
