"""Section 3 generator ladder: fit G0-G5 on a user-level train split, score on held-out users.

Protocol (PLAN.md Sec. 5):
  * split users 70/30 (``split_seed``); t0 and duration are those of the full trace,
    so train, test and generated traces share one calendar axis;
  * every generator is fit on train only and asked for the test split's session
    count, client count and duration (the ServeGen-style spec);
  * every trace goes through the same ``scoring.summarize`` (same prefix-chain
    synthesis and cache model), and ``scoring.compare`` gives the errors;
  * "R-train" scores the real train split against the real test split. It is the
    noise floor from user-to-user variation; with ~50 users no generator should be
    expected to beat it by much.

G0 comes from Section 2 (``experiments/s2/servegen_fit.py``, not re-implemented here).
The expected entry point is
    fit_and_generate(train_df, duration_s, n_requests, seed=0, t0=0.0) -> unified DataFrame
If it is missing, G0 is reported as TBD. Its output is given pseudo-sessions and
prefix chains by Section 2's augmentation (c) (``experiments/s2/augment.py``,
conversation-aware, free parameters from the train split); gaps there are
start-to-start because ServeGen has no latencies.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from agentgen.gen import AgentGen, NaiveGenerator
from agentgen.gen.archetypes import ArchetypeModel

from . import scoring

DEFAULT_LEVELS = ["G0", "G1", "G2", "G3", "G4", "G5",
                  "G5-arch", "G5-clients", "G5-gapsplit", "G5-compact"]


def split_users(df: pd.DataFrame, frac_train: float = 0.7, seed: int = 0):
    users = np.array(sorted(df["client_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    k = int(round(frac_train * len(users)))
    tr = set(users[:k])
    m = df["client_id"].isin(tr)
    return df[m].copy(), df[~m].copy()


def _servegen_g0():
    try:
        from experiments.s2 import servegen_fit  # type: ignore
        return getattr(servegen_fit, "fit_and_generate", None)
    except Exception:  # noqa: BLE001
        return None


def run_split(df: pd.DataFrame, split_seed: int = 0, gen_seeds=(0,), levels=DEFAULT_LEVELS,
              unit: str = "user", k: int | None = None, keep_traces: bool = False, log=print):
    tcol = "t_abs"
    t0 = float(df[tcol].min())
    duration = float(df[tcol].max() - t0) + 1.0
    train, test = split_users(df, seed=split_seed)
    n_sess, n_cli = test["session_id"].nunique(), test["client_id"].nunique()
    log(f"[split {split_seed}] train users={train['client_id'].nunique()} "
        f"sessions={train['session_id'].nunique()} | test users={n_cli} sessions={n_sess}")
    R = scoring.summarize(test, t0, duration)
    summaries = {"Real-test": R, "R-train": scoring.summarize(train, t0, duration)}
    traces = {"Real-test": test, "R-train": train} if keep_traces else {}
    model = ArchetypeModel.fit(train, unit=unit, k=k, seed=split_seed)
    rows = [{"split": split_seed, "seed": -1, "gen": "R-train",
             "req_ratio": summaries["R-train"]["n_req"] / R["n_req"],
             **scoring.compare(R, summaries["R-train"])}]
    stats_g0 = None
    for g in levels:
        for s in gen_seeds:
            tic = time.time()
            if g == "G0":
                fg = _servegen_g0()
                if fg is None:
                    continue
                raw = fg(train, duration, int(len(test)), seed=s, t0=t0)
                # ServeGen emits independent requests. For cache/session metrics we use
                # Section 2's charitable augmentation (c) "conversation-aware": pseudo-
                # conversations with real ITTs and real session lengths (from TRAIN).
                from experiments.s2 import augment  # type: ignore
                if stats_g0 is None:
                    stats_g0 = augment.real_stats(train)
                gen = augment.conversation_aware(raw, stats_g0, seed=s)
                S = scoring.summarize(gen, t0, duration)
            elif g == "G1":
                gen = NaiveGenerator().fit(train).generate(n_sess, duration, seed=s, t0=t0)
                S = scoring.summarize(gen, t0, duration)
            else:
                ag = AgentGen.level(g, unit=unit, k=k).fit(train, t0, duration, model=model)
                gen = ag.generate(n_sess, duration, n_cli, seed=s, t0=t0)
                S = scoring.summarize(gen, t0, duration)
            rows.append({"split": split_seed, "seed": s, "gen": g, "req_ratio": S["n_req"] / R["n_req"],
                         **scoring.compare(R, S)})
            if s == gen_seeds[0]:
                summaries[g] = S
                if keep_traces:
                    traces[g] = gen
            log(f"  {g:<12} seed={s} req={len(gen):>7} ({time.time() - tic:.1f}s)")
    return pd.DataFrame(rows), summaries, model, traces
