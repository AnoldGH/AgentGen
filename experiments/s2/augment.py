"""Charitable augmentations that give ServeGen output a prefix/session structure.

ServeGen emits independent (timestamp, input_tokens, output_tokens) requests: no
content, no hash ids, and no session or dependency fields.  To measure what a
prefix cache would see, we have to *add* structure.  Each augmentation below is
chosen to favor ServeGen: wherever there is a free parameter, we set it from the
real trace.  The token lengths and timestamps of the ServeGen output are never
changed; only session membership and block ids are added.

Prefix-chain rule (shared by b, c, d):
  A pseudo-session holds a context = a list of 64-token block ids.  A request with
  nb = ceil(in_tokens/64) blocks that joins the session reuses the first
  min(nb, len(context)) blocks and gets fresh ids for the rest.  Afterwards the
  context is that request's blocks plus ceil(out_tokens/64) fresh blocks, since
  the response is appended to the history the next call sends.  This is the
  "chat history is a prefix" model of ServeGen's multi-turn mocking (§6.1).

(a) unique      Each request is its own session with fresh blocks.  This is the
                literal reading of ServeGen output; its hit ratio is ~0 by
                construction (the lower bound).
(b) random      Random pseudo-sessions.  Session lengths are drawn from the real
                trace's requests-per-session distribution.  A new session opens
                while fewer than K are open, where K = the real trace's
                time-averaged number of active sessions; otherwise the request
                joins a uniformly random open session.  Timing is ignored.
(c) conv        Conversation-aware, in the spirit of ServeGen §5.2/§6.1 (the
                "ITT" upsampling that preserves inter-turn times).  Each open
                conversation has a due time = last arrival + an ITT sample.  A
                request joins the most overdue conversation (same client if
                labelled), else opens a new one.  Conversations drop once they are
                overdue by more than `max_wait_s`.  ITTs come from the real trace's
                intra-session inter-arrival times (default), or from ServeGen's own
                released conversations (`itt_source="servegen"`).  Lengths come from
                the real trace.  Note: "conversation-aware mocking" is described in
                the paper but not present in the released code at d70c8b2, so this
                is our reimplementation.
(d) oracle      Growth-aware upper bound (NOT something ServeGen does).  A request
                joins the open session whose context is longest while still <= its
                own length, so it reuses as many blocks as possible.  Sessions idle
                longer than the real P99 intra-session gap are closed.  It bounds what
                *any* post-hoc grouping of ServeGen's i.i.d. lengths can achieve.
"""
from __future__ import annotations

import heapq
import json

import numpy as np
import pandas as pd

from experiments.s2.common import BLOCK_SIZE, SERVEGEN_DIR, active_sessions


class _Ids:
    def __init__(self, start=1 << 44):
        self.n = start

    def fresh(self, k):
        k = max(int(k), 0)
        a = np.arange(self.n, self.n + k, dtype=np.int64)
        self.n += k
        return a


def _nblocks(tok):
    return int(np.ceil(max(float(tok), 1.0) / BLOCK_SIZE))


def _emit(df, sess, hids, newtok, tag):
    out = df.copy()
    out["session_id"] = [f"{tag}-{s}" for s in sess]
    out["hash_ids"] = pd.Series(hids, index=out.index, dtype=object)
    out["block_size"] = BLOCK_SIZE
    out["new_tokens"] = newtok
    out["source"] = out["source"].astype(str) + f"+aug:{tag}"
    out = out.sort_values(["session_id", "t_abs"], kind="stable")
    g = out.groupby("session_id", sort=False)
    out["req_idx"] = g.cumcount()
    out["turn_idx"] = 0  # ServeGen has no notion of turns
    out["t_rel"] = out["t_abs"] - g["t_abs"].transform("min")
    # NB: START->START within the pseudo-session (ServeGen has no latencies), unlike the
    # core loaders' END->START idle gap.  S2 metrics use start-to-start for every workload.
    out["gap_before_s"] = out["t_abs"] - g["t_abs"].shift(1)
    out["kind"] = np.where(out["req_idx"] == 0, "user", "unknown")
    return out.sort_values("t_abs", kind="stable")


def _join(ctx, nb, ids):
    pb = min(nb, len(ctx))
    h = np.concatenate([ctx[:pb], ids.fresh(nb - pb)])
    return h, pb


def real_stats(real: pd.DataFrame) -> dict:
    """Free parameters for the augmentations, taken from the real trace."""
    per = real.groupby("session_id").size().to_numpy()
    t = real.sort_values(["session_id", "t_abs"])
    same = t["session_id"].to_numpy()[1:] == t["session_id"].to_numpy()[:-1]
    iat = np.diff(t["t_abs"].to_numpy(float))[same]
    grid = np.linspace(real["t_abs"].min(), real["t_abs"].max(), 2000)
    act = active_sessions(real, grid)
    return dict(sess_len=per, itt=iat[iat >= 0], K=max(int(round(act[act > 0].mean())), 1),
                max_wait_s=float(np.percentile(iat, 99)) if len(iat) else 3600.0)


def unique(gen: pd.DataFrame, **_):
    ids = _Ids()
    hids = [ids.fresh(_nblocks(x)) for x in gen["in_tokens"]]
    return _emit(gen, range(len(gen)), hids, gen["in_tokens"].to_numpy(), "a_unique")


def random_sessions(gen: pd.DataFrame, stats: dict, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = _Ids()
    open_s: list[list] = []  # [sid, remaining, ctx]
    sess, hids, newt = [], [], []
    nxt = 0
    for x, y in zip(gen["in_tokens"].to_numpy(), gen["out_tokens"].to_numpy()):
        nb = _nblocks(x)
        if len(open_s) < stats["K"]:
            open_s.append([nxt, int(rng.choice(stats["sess_len"])), np.empty(0, np.int64)])
            nxt += 1
            j = len(open_s) - 1
        else:
            j = int(rng.integers(len(open_s)))
        s = open_s[j]
        h, pb = _join(s[2], nb, ids)
        sess.append(s[0]); hids.append(h); newt.append(max(int(x) - pb * BLOCK_SIZE, 0))
        s[2] = np.concatenate([h, ids.fresh(_nblocks(y))])
        s[1] -= 1
        if s[1] <= 0:
            open_s.pop(j)
    return _emit(gen, sess, hids, np.array(newt), "b_random")


def _servegen_itts():
    d = json.load(open(SERVEGEN_DIR / "data" / "conversations" / "conversations_hashed.json"))
    itt = np.concatenate([np.diff([t["timestamp"] for t in c]) for c in d if len(c) > 1])
    lens = np.array([len(c) for c in d])
    return itt[itt >= 0], lens


def conversation_aware(gen: pd.DataFrame, stats: dict, seed: int = 0, itt_source: str = "real"):
    rng = np.random.default_rng(seed)
    ids = _Ids()
    if itt_source == "servegen":
        itt, lens = _servegen_itts()
    else:
        itt, lens = stats["itt"], stats["sess_len"]
    max_wait = stats["max_wait_s"]
    clients = gen["client_id"].fillna("all").to_numpy()
    heaps: dict = {}  # client -> heap of (due, sid)
    state: dict = {}  # sid -> [remaining, ctx]
    sess, hids, newt = [], [], []
    nxt = 0
    for t, x, y, c in zip(gen["t_abs"].to_numpy(float), gen["in_tokens"].to_numpy(),
                          gen["out_tokens"].to_numpy(), clients):
        h_ = heaps.setdefault(c, [])
        sid = None
        while h_ and h_[0][0] <= t:
            due, cand = heapq.heappop(h_)
            if t - due <= max_wait:
                sid = cand
                break
            state.pop(cand, None)  # stale conversation: drop
        if sid is None:
            sid = nxt; nxt += 1
            state[sid] = [int(rng.choice(lens)), np.empty(0, np.int64)]
        st = state[sid]
        h, pb = _join(st[1], _nblocks(x), ids)
        sess.append(sid); hids.append(h); newt.append(max(int(x) - pb * BLOCK_SIZE, 0))
        st[1] = np.concatenate([h, ids.fresh(_nblocks(y))])
        st[0] -= 1
        if st[0] > 0:
            heapq.heappush(h_, (t + float(rng.choice(itt)), sid))
        else:
            state.pop(sid, None)
    tag = "c_conv" if itt_source == "real" else "c_conv_sgitt"
    return _emit(gen, sess, hids, np.array(newt), tag)


def oracle_growth(gen: pd.DataFrame, stats: dict, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = _Ids()
    open_s: list[list] = []  # [sid, remaining, ctx, last_t]
    sess, hids, newt = [], [], []
    nxt = 0
    max_wait = stats["max_wait_s"]
    for t, x, y in zip(gen["t_abs"].to_numpy(float), gen["in_tokens"].to_numpy(), gen["out_tokens"].to_numpy()):
        nb = _nblocks(x)
        open_s = [s for s in open_s if t - s[3] <= max_wait]  # idle expiry
        best, bl = -1, -1
        for j, s in enumerate(open_s):
            L = len(s[2])
            if bl < L <= nb:
                best, bl = j, L
        if best < 0 or (len(open_s) < stats["K"] and bl == 0):
            open_s.append([nxt, int(rng.choice(stats["sess_len"])), np.empty(0, np.int64), t])
            nxt += 1
            best = len(open_s) - 1
        s = open_s[best]
        h, pb = _join(s[2], nb, ids)
        sess.append(s[0]); hids.append(h); newt.append(max(int(x) - pb * BLOCK_SIZE, 0))
        s[2] = np.concatenate([h, ids.fresh(_nblocks(y))])
        s[3] = t
        s[1] -= 1
        if s[1] <= 0:
            open_s.pop(best)
    return _emit(gen, sess, hids, np.array(newt), "d_oracle")


AUGMENTATIONS = {
    "a_unique": lambda g, st, seed=0: unique(g),
    "b_random": random_sessions,
    "c_conv": conversation_aware,
    "c_conv_sgitt": lambda g, st, seed=0: conversation_aware(g, st, seed, itt_source="servegen"),
    "d_oracle": oracle_growth,
}
