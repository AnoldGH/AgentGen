"""Synthetic, schema-conforming stand-in for TraceLab (testing only).

This is NOT data and none of its numbers may appear in the report. It exists so
the Section 3 pipeline can be exercised end to end before the core agent's
``data/processed/*.parquet`` files exist. It is written independently of
``agentgen.gen`` (different code path and different distribution families), so a
generator that does well on it is not merely reproducing itself.

Planted structure: three latent user types (light / coder / deep-loop) with
different turn, step and tool mixes; Zipf-like user activity; diurnal and
weekday modulation; bimodal gaps (tool seconds vs human minutes to hours);
context compaction above about 160K tokens.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TYPES = {
    "light": dict(p=0.45, turns=2.0, steps=3.0, tools=["Read", "Grep", "Glob"], new=900, sys=14000),
    "coder": dict(p=0.40, turns=6.0, steps=8.0, tools=["Read", "Edit", "Bash", "Grep", "Write"], new=1500, sys=16000),
    "deep":  dict(p=0.15, turns=3.0, steps=30.0, tools=["Bash", "Edit", "Read", "Task", "TodoWrite"], new=2200, sys=18000),
}


def make(n_users: int = 52, days: int = 21, seed: int = 0, sessions_total: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = 1.75e9
    dur = days * 86400.0
    names = list(TYPES)
    utype = rng.choice(names, n_users, p=[TYPES[n]["p"] for n in names])
    w = 1.0 / np.arange(1, n_users + 1) ** 0.9
    rng.shuffle(w)
    per_user = rng.multinomial(sessions_total, w / w.sum())
    rows = []
    sid = 0
    for u in range(n_users):
        T = TYPES[utype[u]]
        # bursty user activity: sessions cluster around a few "work periods"
        centers = rng.uniform(0, dur, max(1, per_user[u] // 6 + 1))
        for _ in range(per_user[u]):
            st = (rng.choice(centers) + rng.normal(0, 3 * 3600)) % dur
            hour = (st / 3600) % 24
            if rng.random() > 0.25 + 0.75 * np.exp(-((hour - 14) / 4) ** 2):  # diurnal thinning
                st = (st + 12 * 3600) % dur
            t = t0 + st
            n_turns = 1 + rng.poisson(T["turns"] - 1) + (rng.random() < 0.1) * rng.integers(0, 20)
            ctx = T["sys"] * rng.uniform(0.8, 1.2)
            out_prev = 0
            k = 0
            for turn in range(n_turns):
                n_steps = 1 + int(rng.gamma(0.8, T["steps"] / 0.8))
                for s in range(n_steps):
                    if k == 0:
                        gap, new, prefix = 0.0, ctx, 0.0
                        kind = "user"
                    else:
                        if s == 0:
                            gap = float(np.exp(rng.normal(np.log(240), 1.8)))
                            new = rng.gamma(2, 150)
                            kind = "user"
                        else:
                            gap = float(rng.weibull(0.7) * 6)
                            new = rng.gamma(1.2, T["new"])
                            kind = "tool_result"
                        prefix = ctx + out_prev
                        if ctx > 160_000 and rng.random() < 0.5:
                            kind, prefix, new = "compaction", 12_000.0, rng.uniform(15_000, 30_000)
                        elif rng.random() < 0.03:  # occasional in-session miss
                            prefix *= rng.uniform(0.2, 0.9)
                    t += gap
                    in_tok = prefix + new
                    last = s == n_steps - 1
                    out = int(rng.lognormal(np.log(600 if last else 150), 0.9))
                    tl = [] if last else list(rng.choice(T["tools"], 1 + rng.poisson(0.2)))
                    rows.append(dict(
                        source="synthetic", client_id=f"u{u}", session_id=f"syn:{sid}",
                        parent_session_id=None, req_idx=k, turn_idx=turn, kind=kind,
                        t_abs=t, t_rel=None, in_tokens=int(in_tok), new_tokens=int(new),
                        cached_tokens_reported=int(prefix), out_tokens=out, hash_ids=None,
                        block_size=None, gap_before_s=gap, tool_names=tl,
                        tool_latency_s=None, is_error=False))
                    ctx, out_prev = in_tok, out
                    k += 1
            sid += 1
    df = pd.DataFrame(rows)
    df["t_rel"] = df["t_abs"] - df.groupby("session_id")["t_abs"].transform("min")
    return df


if __name__ == "__main__":
    d = make()
    print(d.shape, d["session_id"].nunique(), d["client_id"].nunique())
    print(d.describe().T)
