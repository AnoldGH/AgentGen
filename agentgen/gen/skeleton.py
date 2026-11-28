"""Session skeleton: session -> turns -> steps -> gaps, closed-loop in a session.

``SkeletonParams.fit(df)`` fits, from a unified-schema frame:

  turns_per_session   count >= 1  (geometric vs negative binomial, AIC)
  steps_per_turn      count >= 1  (same)
  first_in            input tokens of a session's first request
  new_turn_start      fresh tokens appended at a turn start (user message)
  new_step            fresh tokens appended at an intra-turn step (tool result)
  reuse_turn_start /  share of (in_prev + out_prev) carried as prefix into the
  reuse_step          next request (empirical; mostly ~1, < 1 = in-session drop)
  out_step / out_last output tokens at intra-turn steps / at the turn's final step
  latency             LLM call duration (start -> end), latency_s
  gap_tool            idle gaps (prev END -> START) before intra-turn requests (tool time)
  gap_human           gaps before turn-start requests (human idle)
  gap_pooled          all gaps pooled (used when split_gaps=False)
  compaction          threshold context (pre-compaction input), post/pre ratio,
                      prefix kept, and the observed share of compacting sessions
  tools_per_step      tool calls per request (count >= 0); tool_mix frequencies

Continuous quantities use ``fit_continuous`` (lognormal if KS <= 0.05, else
empirical inverse CDF). Quantities are sampled independently given the
archetype; that independence is an explicit v0 assumption (e.g. no correlation
between steps/turn and tokens/step inside one archetype).

``sample_session`` emits one session. Placement is closed-loop: request k+1 starts
at start_k + latency_k + gap_{k+1}, i.e. only after request k has returned (gaps are
END-to-START idle times, as in the data). ``slowdown`` > 1 multiplies the sampled
LLM latency, which stretches the session instead of keeping wall-clock offsets
fixed (what an open-loop replay would do).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .common import Dist, fit_continuous, fit_count, prepare_real



@dataclass
class SkeletonParams:
    dists: dict = field(default_factory=dict)
    compaction: dict = field(default_factory=dict)
    tool_mix: dict = field(default_factory=dict)
    n_sessions: int = 0

    # ------------------------------------------------------------------ fitting
    @staticmethod
    def fit(df: pd.DataFrame, prepared: bool = False) -> "SkeletonParams":
        d = df if prepared else prepare_real(df)
        turn_key = d["turn_start"].cumsum()
        steps = d.groupby(turn_key).size()
        turns = d.groupby("session_id")["turn_start"].sum()
        nonfirst = ~d["first"]
        ts = d["turn_start"] & nonfirst
        intra = ~d["turn_start"]
        normal = ~d["compaction"]
        ntools = d["tool_names"].map(lambda v: len(v) if isinstance(v, (list, np.ndarray)) else 0) \
            if "tool_names" in d else pd.Series(0, index=d.index)
        dists = {
            "turns_per_session": fit_count(turns, 1),
            "steps_per_turn": fit_count(steps, 1),
            "first_in": fit_continuous(d.loc[d["first"], "in_tokens"]),
            "new_turn_start": fit_continuous(d.loc[ts & normal, "new_tokens"]),
            "new_step": fit_continuous(d.loc[intra & normal, "new_tokens"]),
            "reuse_turn_start": _fit_unit(d.loc[ts & normal, "reuse"]),
            "reuse_step": _fit_unit(d.loc[intra & normal, "reuse"]),
            "out_step": fit_continuous(d.loc[~d["turn_last"], "out_tokens"]),
            "out_last": fit_continuous(d.loc[d["turn_last"], "out_tokens"]),
            "gap_tool": fit_continuous(d.loc[intra, "gap"]),
            "gap_human": fit_continuous(d.loc[ts, "gap"]),
            "gap_pooled": fit_continuous(d.loc[nonfirst, "gap"]),
            "tools_per_step": fit_count(ntools, 0),
            "latency": fit_continuous(d["latency"]) if "latency" in d else Dist("const", {"value": 0.0}),
        }
        comp = d["compaction"]
        in_prev = d["in_tokens"].shift()
        compaction = {"session_share": float(d.groupby("session_id")["compaction"].any().mean()),
                      "n_events": int(comp.sum())}
        if comp.sum() >= 3:
            compaction.update({
                "threshold": fit_continuous(in_prev[comp]).to_dict(),
                "ratio": fit_continuous((d.loc[comp, "in_tokens"] / in_prev[comp]).clip(0, 1)).to_dict(),
                "keep_prefix_tokens": float(d.loc[comp, "prefix"].median()),
            })
        mix = {}
        if "tool_names" in d:
            for v in d["tool_names"]:
                if isinstance(v, (list, np.ndarray)):
                    for t in v:
                        mix[str(t)] = mix.get(str(t), 0) + 1
        tot = sum(mix.values()) or 1
        top = dict(sorted(mix.items(), key=lambda kv: -kv[1])[:25])
        tool_mix = {k: v / tot for k, v in top.items()}
        return SkeletonParams(dists, compaction, tool_mix, int(d["session_id"].nunique()))

    # ------------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict:
        comp = dict(self.compaction)
        return {"n_sessions": self.n_sessions,
                "dists": {k: v.to_dict() for k, v in self.dists.items()},
                "compaction": comp, "tool_mix": {k: round(v, 5) for k, v in self.tool_mix.items()}}

    @staticmethod
    def from_dict(x: dict) -> "SkeletonParams":
        return SkeletonParams({k: Dist.from_dict(v) for k, v in x["dists"].items()},
                              x.get("compaction", {}), x.get("tool_mix", {}), x.get("n_sessions", 0))

    # ----------------------------------------------------------------- sampling
    def sample_session(self, rng: np.random.Generator, *, session_id: str, client_id: str,
                       t_start: float, split_gaps: bool = True, compaction: bool = True,
                       slowdown: float = 1.0, max_steps: int = 5000) -> list[dict]:
        D = self.dists
        n_turns = int(D["turns_per_session"].sample(rng))
        comp_on = compaction and "threshold" in self.compaction
        if comp_on:
            thr_d = Dist.from_dict(self.compaction["threshold"])
            thr = float(thr_d.sample(rng))
            ratio_d = Dist.from_dict(self.compaction["ratio"])
            keep = float(self.compaction.get("keep_prefix_tokens", 0.0))
        tools = list(self.tool_mix.keys())
        tp = np.array(list(self.tool_mix.values())) if tools else None
        if tp is not None:
            tp = tp / tp.sum()
        rows, t, k = [], t_start, 0
        in_prev = out_prev = 0.0
        lat_prev = 0.0
        for turn in range(n_turns):
            n_steps = int(D["steps_per_turn"].sample(rng))
            for step in range(n_steps):
                kind = "user" if step == 0 else "tool_result"
                if k == 0:
                    in_tok = max(1.0, float(D["first_in"].sample(rng)))
                    prefix, gap = 0.0, 0.0
                else:
                    if comp_on and in_prev > thr:
                        kind = "compaction"
                        in_tok = max(1.0, float(ratio_d.sample(rng)) * in_prev)
                        prefix = min(keep, in_tok)
                        thr = float(thr_d.sample(rng))
                    else:
                        reuse = D["reuse_turn_start" if step == 0 else "reuse_step"]
                        newd = D["new_turn_start" if step == 0 else "new_step"]
                        prefix = float(np.clip(reuse.sample(rng), 0, 1)) * (in_prev + out_prev)
                        in_tok = prefix + max(0.0, float(newd.sample(rng)))
                    if split_gaps:
                        gap = float(D["gap_human" if step == 0 else "gap_tool"].sample(rng))
                    else:
                        gap = float(D["gap_pooled"].sample(rng))
                last = step == n_steps - 1
                out = max(1.0, float(D["out_last" if last else "out_step"].sample(rng)))
                t += lat_prev * slowdown + gap  # closed loop: wait for the previous response
                lat = max(0.0, float(D["latency"].sample(rng))) if "latency" in D else 0.0
                nt = int(D["tools_per_step"].sample(rng)) if tools and not last else 0
                rows.append({
                    "client_id": client_id, "session_id": session_id, "parent_session_id": None,
                    "req_idx": k, "turn_idx": turn, "kind": kind, "t_abs": t,
                    "t_rel": t - t_start, "in_tokens": round(in_tok),
                    "new_tokens": round(in_tok - prefix), "out_tokens": round(out),
                    "gap_before_s": gap, "latency_s": lat * slowdown,
                    "tool_names": list(rng.choice(tools, nt, p=tp)) if nt else [],
                })
                in_prev, out_prev, lat_prev = round(in_tok), round(out), lat
                k += 1
                if k >= max_steps:
                    return rows
        return rows


def _fit_unit(x) -> Dist:
    """Empirical inverse CDF of a [0,1] quantity (reuse share)."""
    x = pd.Series(x).dropna().clip(0, 1)
    if len(x) == 0:
        return Dist("const", {"value": 1.0}, 0, {"note": "no data; full reuse assumed"})
    from .common import _QLEVELS
    return Dist("empirical", {"q": _QLEVELS.tolist(), "x": np.quantile(x, _QLEVELS).tolist()},
                len(x), {"mean": float(x.mean())})
