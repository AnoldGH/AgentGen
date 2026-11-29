"""Evaluation protocol for session generators (CONTRACT_sessions.md, PLAN_sessions.md Sec. 5).

    python -m experiments.sessions.evaluate --variant <name>          # score one variant
    python -m experiments.sessions.evaluate --compare a b [--target m] # improvement rule, b over a
    python -m experiments.sessions.evaluate --list
    options: --source tracelab|copilot_azure_sample|weka_full   --splits N --seeds N   --no-cache

Protocol
  * TraceLab, split by developer (client_id) 70/30: ``SPLITS`` x ``SEEDS`` (fixed below). The split
    algorithm and seeds are those of the earlier ladder (``experiments/s3/ladder.split_users``).
  * A variant is fit on the training developers and asked for as many sessions as the held-out
    developers have; ``phi.compare_summaries`` scores it against the held-out sessions.
  * Anchors on every metric: ``floor`` (training sessions vs. held-out sessions: real vs. real),
    ``replay`` (training sessions resampled with replacement), ``bad`` (i.i.d. per request).
    They are computed once and cached in ``out/_anchors/`` (keyed on the code and data; use
    ``--no-cache`` to force).
  * Verdicts (``phi.summary_table``): good = within one sd of the floor (sd of the floor over
    splits), bad = no better than the bad anchor. ``--compare`` applies ``phi.improvement``.
  * Only session-internal metrics are scored; nothing reads session start times.
  * Sources without developer ids are split by ROOT session (children follow their root): for
    Copilot-Azure that is a session split, for Weka (``--source weka_full``) the split of
    ``fill_validate.split_roots``. ``n_sessions`` asked of a variant = held-out root sessions.
  * Weka has real hash ids, so its reference summaries use ``agentgen.cachesim`` and every variant
    is simulated with it too (own ids if it has them, else logical chains). Its fan-out and
    root-scope metrics are active. It has no user/tool trigger labels and no turn_idx, so these
    are n/a there: f_turns, f_calls_per_turn, f_tool_wait_med_s, f_human_pause_med_s,
    f_tool_share_*, c_tool_wait, c_human_pause, lag1_resid_tool_wait (the n/a line printed under
    the table lists them). There the joint metric uses calls only (turns and tokens/turn are
    undefined) and hit_by_pos is by position in the session.
  * Noise: ``--splits N --seeds N`` use splits 0..N-1 and seeds 0..N-1 (default 3 x 2, unchanged).
    Anchors are cached per (split, seed), so a larger run only computes what is missing.
    Non-default runs write to ``out/<name>[@source]__<N>x<M>/``.

Output: ``out/<name>/metrics.csv`` (one row per split x seed x metric: value and the three anchors
for that split/seed) and ``out/<name>/summary.csv`` (the printed table).

Level 2 engine: TraceLab has no hash_ids, so both sides use the closed form (``phi`` docstring).
A variant that returns hash_ids on every row is simulated with ``agentgen.cachesim`` on both
sides; the cached anchors stay valid because the two engines agree exactly on logical chains for
unbounded/TTL (the LRU columns differ in the third decimal).
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

import agentgen  # noqa: F401  (sets MKL_THREADING_LAYER before numpy-heavy work)
from agentgen.schema import read_parquet
from agentgen.sessions import phi

from .registry import VARIANTS, load_all

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
SPLITS = (0, 1, 2)      # developer-split seeds
SEEDS = (0, 1)          # generator seeds
TRAIN_FRAC = 0.7
ANCHORS = ("floor", "replay", "bad")
_COLS = ["source", "client_id", "session_id", "parent_session_id", "req_idx", "turn_idx", "kind", "t_abs",
         "t_rel", "in_tokens", "new_tokens", "cached_tokens_reported", "out_tokens", "gap_before_s",
         "tool_names", "tool_latency_s", "is_error", "model", "latency_s", "t_root_rel", "hash_ids", "block_size"]


def load(source: str = "tracelab") -> pd.DataFrame:
    import pyarrow.parquet as pq
    p = ROOT / "data" / "processed" / f"{source}.parquet"
    have = set(pq.read_schema(p).names)
    return read_parquet(p, columns=[c for c in _COLS if c in have])


def root_ids(df: pd.DataFrame) -> pd.Series:
    """Root session of every row: parent_session_id when set, else session_id."""
    if "parent_session_id" not in df or not df["parent_session_id"].notna().any():
        return df["session_id"]
    return df["parent_session_id"].where(df["parent_session_id"].notna(), df["session_id"])


def split_unit(df: pd.DataFrame) -> tuple:
    """(name, key per row) of the split unit: developer when the trace has ids, else root session."""
    if df["client_id"].notna().any():
        return "developers", df["client_id"]
    return "root sessions", root_ids(df)


def split_developers(df: pd.DataFrame, seed: int, frac_train: float = TRAIN_FRAC):
    """70/30 split by developer; identical to ``experiments.s3.ladder.split_users``. Without
    developer ids: by root session, children following their root (= ``fill_validate.split_roots``;
    a plain session split when the trace has no parent links)."""
    _, key = split_unit(df)
    users = np.array(sorted(key.dropna().unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    k = int(round(frac_train * len(users)))
    m = key.isin(set(users[:k]))
    return df[m].copy(), df[~m].copy()


class SplitContext:
    """Train/test frames of one developer split with the held-out summary computed once."""

    def __init__(self, df: pd.DataFrame, split: int):
        self.split = split
        self.train, self.test = split_developers(df, split)
        self.n_sessions = int(root_ids(self.test).nunique())
        self.engine = "cachesim" if phi._has_hashes(self.test) else "closed"  # real hash ids: use them
        self.R = phi.summarize(self.test, engine=self.engine)
        self._R_cs = None
        self._T = None

    @property
    def T(self):
        if self._T is None:
            self._T = phi.summarize(self.train, engine=self.engine)
        return self._T

    def score(self, synth) -> dict:
        synth = phi._as_frame(synth)
        if self.engine == "cachesim":
            R, S = self.R, phi.summarize(synth, engine="cachesim")
        elif phi._has_hashes(synth):
            if self._R_cs is None:
                self._R_cs = phi.summarize(self.test, engine="cachesim")
            R, S = self._R_cs, phi.summarize(synth, engine="cachesim")
        else:
            R, S = self.R, phi.summarize(synth, engine="closed")
        e = phi.compare_summaries(R, S)
        e.update(phi.novelty(self.T["feats"], S["feats"], self.R["feats"]))
        return e


def _rows(variant, split, seed, e: dict) -> list:
    return [{"variant": variant, "split": split, "seed": seed, "metric": m, "value": v} for m, v in e.items()]


def run(names, df: pd.DataFrame, splits=SPLITS, seeds=SEEDS, log=print) -> pd.DataFrame:
    """Score the named variants ("floor" is allowed) on every split x seed. Long frame."""
    rows = []
    for sp in splits:
        tic = time.time()
        ctx = SplitContext(df, sp)
        unit = split_unit(df)[0]
        log(f"[split {sp}] train: {split_unit(ctx.train)[1].nunique()} {unit}, "
            f"{ctx.train['session_id'].nunique()} sessions | held-out: {split_unit(ctx.test)[1].nunique()} {unit}, "
            f"{ctx.test['session_id'].nunique()} sessions, {ctx.n_sessions} roots ({time.time() - tic:.1f}s)")
        for name in names:
            if name == "floor":  # real vs. real; no generator seed, repeated so every variant has the same rows
                e = phi.compare_summaries(ctx.R, ctx.T)
                for s in seeds:
                    rows += _rows(name, sp, s, e)
                continue
            for s in seeds:
                tic = time.time()
                synth = phi._as_frame(VARIANTS[name](ctx.train, ctx.n_sessions, s))
                t_gen = time.time() - tic
                tic = time.time()
                rows += _rows(name, sp, s, ctx.score(synth))
                log(f"  {name:<10} seed={s} sessions={synth['session_id'].nunique()} calls={len(synth)} "
                    f"(generate {t_gen:.1f}s, score {time.time() - tic:.1f}s)")
    return pd.DataFrame(rows)


def _key(source: str, splits, seeds) -> str:
    h = hashlib.sha1()
    here = Path(__file__).resolve()
    for p in (here, Path(phi.__file__), Path(phi.__file__).with_name("types.py")):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    st = (ROOT / "data" / "processed" / f"{source}.parquet").stat()
    h.update(f"{source}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


def anchors(df, source="tracelab", splits=SPLITS, seeds=SEEDS, use_cache=True, log=print) -> pd.DataFrame:
    """Anchor metrics for the requested splits x seeds. The cache (keyed on code and data, not on the
    run size) holds every (split, seed) computed so far; only missing pairs are computed, one split
    at a time, and saved as they finish."""
    d = OUT / ("_anchors" if source == "tracelab" else f"_anchors_{source}")
    key = _key(source, splits, seeds)
    a = None
    if use_cache and (d / "metrics.csv").exists() and (d / "key.txt").exists() \
            and (d / "key.txt").read_text().strip() == key:
        a = pd.read_csv(d / "metrics.csv")
    have = set() if a is None else set(zip(a["split"], a["seed"]))
    for sp in splits:
        miss = [s for s in seeds if (sp, s) not in have]
        if not miss:
            continue
        log(f"computing anchors (floor, replay, bad): split {sp}, seeds {miss} ...")
        new = run(list(ANCHORS), df, (sp,), miss, log)
        a = new if a is None else pd.concat([a, new], ignore_index=True)
        d.mkdir(parents=True, exist_ok=True)
        a.to_csv(d / "metrics.csv", index=False)
        (d / "key.txt").write_text(key)
    return a[a["split"].isin(list(splits)) & a["seed"].isin(list(seeds))].reset_index(drop=True)


def out_dir(name: str, source: str = "tracelab", splits=SPLITS, seeds=SEEDS) -> Path:
    d = name if source == "tracelab" else f"{name}@{source}"
    if (tuple(splits), tuple(seeds)) != (SPLITS, SEEDS):
        d += f"__{len(splits)}x{len(seeds)}"
    return OUT / d


def _fmt(t: pd.DataFrame) -> str:
    def f(v):
        if isinstance(v, str):
            return v
        if v != v:
            return "-"
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.3g}"
    return t.to_string(formatters={c: f for c in t.columns}, na_rep="-")


def evaluate(name: str, source="tracelab", splits=SPLITS, seeds=SEEDS, use_cache=True, log=print):
    """Run the protocol for one registered variant. Returns (metrics long frame, summary table)."""
    load_all()
    if name not in VARIANTS and name != "floor":
        raise SystemExit(f"unknown variant {name!r}; registered: {sorted(VARIANTS)}")
    tic = time.time()
    df = load(source)
    anc = anchors(df, source, splits, seeds, use_cache, log)
    own = anc[anc["variant"] == name] if name in ANCHORS else run([name], df, splits, seeds, log)
    long = pd.concat([anc[anc["variant"] != name], own], ignore_index=True)
    wide = anc.pivot_table(index=["split", "seed", "metric"], columns="variant", values="value").reset_index()
    m = own.merge(wide, on=["split", "seed", "metric"], how="left")
    m.insert(4, "level", m["metric"].map(phi.METRICS))
    out = out_dir(name, source, splits, seeds)
    out.mkdir(parents=True, exist_ok=True)
    m[["variant", "split", "seed", "metric", "level", "value", *ANCHORS]].to_csv(out / "metrics.csv", index=False)
    table = phi.summary_table(long, name)
    table.to_csv(out / "summary.csv")
    log(f"\n=== {name}: mean over {len(splits)} splits ({split_unit(df)[0]}) x {len(seeds)} seeds on {source} "
        f"(errors vs. held-out; lower is better; sd = floor sd over splits) ===")
    log(_fmt(table))
    na = list(table.index[table["verdict"] == "n/a"])
    if na:
        log(f"\nn/a on {source} (the source or the variant cannot provide them): " + ", ".join(na))
    v = table["verdict"].value_counts()
    log(f"\nverdicts: " + ", ".join(f"{k or 'info'}={n}" for k, n in v.items())
        + f" | wrote {out / 'metrics.csv'} | {time.time() - tic:.0f}s")
    return m, table


def compare(a: str, b: str, target: str | None = None, log=print):
    """Improvement rule for b over a, from their metrics.csv files. ``a`` / ``b`` are directory names
    under ``out/`` (e.g. ``gen``, ``gen@copilot_azure_sample``, ``gen__10x2``)."""
    frames = []
    for v in (a, b):
        p = OUT / v / "metrics.csv"
        if not p.exists():
            raise SystemExit(f"{p} missing: run --variant {v} first")
        frames.append(pd.read_csv(p).assign(variant=v))  # the directory name identifies the run
    fl = frames[0][["split", "seed", "metric", "floor"]].rename(columns={"floor": "value"}).assign(variant="floor")
    long = pd.concat([f[["variant", "split", "seed", "metric", "value"]] for f in frames] + [fl], ignore_index=True)
    t, verdict = phi.improvement(long, a, b, target)
    log(f"=== {b} vs. {a} (delta = {b} - {a}; a change counts beyond one floor sd) ===")
    log(_fmt(t))
    log("\n" + verdict)
    return t, verdict


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--target", help="target metric for --compare")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--source", default="tracelab")
    ap.add_argument("--no-cache", action="store_true", help="recompute the anchors")
    ap.add_argument("--splits", type=int, default=len(SPLITS), help="number of splits (0..N-1); default 3")
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="number of generator seeds (0..N-1); default 2")
    a = ap.parse_args(argv)
    if a.list:
        print("variants:", ", ".join(sorted(load_all())))
        print("metrics:", ", ".join(phi.METRICS))
    elif a.compare:
        compare(a.compare[0], a.compare[1], a.target)
    elif a.variant:
        evaluate(a.variant, a.source, tuple(range(a.splits)), tuple(range(a.seeds)), use_cache=not a.no_cache)
    else:
        ap.error("give --variant, --compare or --list")


if __name__ == "__main__":
    main()
