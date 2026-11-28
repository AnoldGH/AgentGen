"""Reference variants: the two anchors that are also generators, and the earlier parametric generator.

g5_old  ``agentgen.gen.pipeline.AgentGen`` with every session-internal element of the old G5
        (archetype skeletons, tool/human gap split, compaction). Session-start placement is not
        scored any more, so the client/arrival layer is switched off (``clients=False``: Poisson
        starts, which no metric here reads). This is the old ladder's "G5-clients" row.
g2_old  the old G2: one pooled skeleton, pooled gaps, no compaction. The mid-report's "0.13 vs
        0.06" prompt-length error and "0.20 vs 0.03" top-5% share quote this rung.
"""
from __future__ import annotations

from agentgen.gen import AgentGen
from agentgen.gen.archetypes import ArchetypeModel
from agentgen.sessions import phi

from .registry import register

register("replay")(phi.anchor_replay)
register("bad")(phi.anchor_bad)

_fit: dict = {}  # the last training frame (held by reference, so its identity is stable) and its model


def _old(level: str, train_df, n_sessions: int, seed: int):
    if _fit.get("train") is not train_df:
        _fit.update(train=train_df, model=ArchetypeModel.fit(train_df, unit="user", k=None, seed=0))
    t0 = float(train_df["t_abs"].min())
    duration = float(train_df["t_abs"].max() - t0) + 1.0
    ag = AgentGen.level(level, unit="user", k=None).fit(train_df, t0, duration, model=_fit["model"])
    return ag.generate(n_sessions, duration, n_clients=1, seed=seed, t0=0.0)


@register("g5_old")
def g5_old(train_df, n_sessions, seed):
    return _old("G5-clients", train_df, n_sessions, seed)


@register("g2_old")
def g2_old(train_df, n_sessions, seed):
    return _old("G2", train_df, n_sessions, seed)
