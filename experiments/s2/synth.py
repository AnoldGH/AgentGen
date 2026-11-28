"""Synthetic, schema-conforming *agentic* trace, used ONLY to test the S2 pipeline.

It is a toy closed-loop coding-agent model and is never used for any reported number.
- U users; each user starts sessions as a Poisson process modulated by a diurnal curve.
- Session = turns (geometric, mean 3); turn = steps (geometric, mean 8).
- Gaps: a turn boundary is a human gap (lognormal, median 120 s); within a turn,
  it is a tool gap (lognormal, median 3 s).
- Closed loop: arrival[k+1] = arrival[k] + service[k] + gap[k+1].
- Context grows: in[k+1] = in[k] + out[k] + new[k+1], with compaction above 128K.
- hash_ids are prefix chains (64-token blocks); `with_hash_ids=False` mimics
  TraceLab (no hash ids, prefix only via in/new tokens).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.s2.common import BLOCK_SIZE, SCHEMA_COLS


def make_synthetic(n_users=12, days=1.0, sessions_per_user_day=6, seed=0,
                   with_hash_ids=True, source="synthetic") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    T = days * 86400
    rows = []
    next_block = 1
    for u in range(n_users):
        lam = sessions_per_user_day / 86400 * rng.lognormal(0, 0.6)
        t = 0.0
        sidx = 0
        while True:
            t += rng.exponential(1 / lam)
            if t >= T:
                break
            # thinning by diurnal curve
            if rng.random() > 0.5 * (1 + np.sin(2 * np.pi * t / 86400)):
                continue
            sid = f"u{u}-s{sidx}"
            sidx += 1
            ctx = int(rng.integers(8000, 20000))
            ids = list(range(next_block, next_block + int(np.ceil(ctx / BLOCK_SIZE))))
            next_block += len(ids)
            tcur, k = t, 0
            n_turns = rng.geometric(1 / 3)
            prev_out = 0
            for turn in range(n_turns):
                n_steps = rng.geometric(1 / 8)
                for step in range(n_steps):
                    if k == 0:
                        new, gap = ctx, np.nan
                    else:
                        new = int(rng.lognormal(np.log(1500), 1.0)) if step else int(rng.lognormal(np.log(300), 0.8))
                        gap = rng.lognormal(np.log(120), 1.0) if step == 0 else rng.lognormal(np.log(3), 1.0)
                        tcur += gap
                        add = prev_out + new
                        kind = "user" if step == 0 else "tool_result"
                        if ctx + add > 128_000:  # compaction
                            ctx = int(rng.integers(15000, 25000))
                            ids = list(range(next_block, next_block + int(np.ceil(ctx / BLOCK_SIZE))))
                            next_block += len(ids)
                            new = ctx
                            kind = "compaction"
                        else:
                            ctx += add
                            nb = int(np.ceil(ctx / BLOCK_SIZE)) - len(ids)
                            ids = ids + list(range(next_block, next_block + max(nb, 0)))
                            next_block += max(nb, 0)
                    out = int(np.clip(rng.lognormal(np.log(200), 1.0), 1, 8000))
                    rows.append(dict(
                        source=source, client_id=f"u{u}", session_id=sid, parent_session_id=None,
                        req_idx=k, turn_idx=turn, kind=("user" if k == 0 else kind),
                        t_abs=tcur, t_rel=tcur - t, in_tokens=ctx, new_tokens=new,
                        cached_tokens_reported=None, out_tokens=out,
                        hash_ids=(list(ids) if with_hash_ids else None),
                        block_size=(BLOCK_SIZE if with_hash_ids else None),
                        gap_before_s=gap, tool_names=None, tool_latency_s=None, is_error=None))
                    service = 2e-4 * new + 0.02 * out
                    tcur += service
                    prev_out = out
                    k += 1
    df = pd.DataFrame(rows, columns=SCHEMA_COLS)
    return df.sort_values("t_abs", kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    d = make_synthetic()
    print(d.shape, d.session_id.nunique(), d.in_tokens.describe())
