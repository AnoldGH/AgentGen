"""G1, NAIVE: i.i.d. session resampling plus Poisson session arrivals.

This is what trace-replay benchmarks do today (design doc Sec. 4, last paragraph):
draw sessions with replacement from the training pool, start them at
homogeneous-Poisson times over the target duration (conditioned on the session
count, i.e. sorted uniforms), and replay each session's recorded intra-session
timing and token counts unchanged.

Every resampled copy is its own client (``client_id`` = session copy), so the
generator has no notion of users. Hash ids are dropped; downstream code
synthesizes per-session prefix chains from in/new tokens exactly as it does for
real TraceLab data, so the real and generated traces are treated identically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import finalize, prepare_real


class NaiveGenerator:
    name = "G1"

    def fit(self, train: pd.DataFrame) -> "NaiveGenerator":
        d = prepare_real(train)
        if "t_rel" not in d or d["t_rel"].isna().any():
            d["t_rel"] = d.groupby("session_id")["gap"].cumsum()
        else:  # re-base so that every session starts at 0
            d["t_rel"] = d["t_rel"] - d.groupby("session_id")["t_rel"].transform("min")
        keep = ["session_id", "req_idx", "turn_idx", "kind", "t_rel", "in_tokens",
                "new_tokens", "out_tokens", "gap", "latency", "tool_names", "tool_latency_s", "is_error"]
        self.pool = d[[c for c in keep if c in d]].copy()
        self.sessions = self.pool["session_id"].unique()
        self._groups = {k: v for k, v in self.pool.groupby("session_id", sort=False)}
        return self

    def generate(self, n_sessions: int, duration_s: float, seed: int = 0,
                 t0: float = 0.0, **_) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        picks = rng.choice(self.sessions, size=n_sessions, replace=True)
        starts = t0 + np.sort(rng.uniform(0, duration_s, n_sessions))
        parts = []
        for i, (sid, st) in enumerate(zip(picks, starts)):
            g = self._groups[sid].copy()
            new_sid = f"g1-s{i}"
            g["source_session"] = sid
            g["session_id"] = new_sid
            g["client_id"] = f"g1-c{i}"
            g["t_abs"] = st + g["t_rel"]
            g["gap_before_s"] = g.pop("gap")
            g["latency_s"] = g.pop("latency")
            parts.append(g)
        out = pd.concat(parts, ignore_index=True)
        return finalize(out, "gen:G1")
