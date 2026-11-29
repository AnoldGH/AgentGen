"""Combined generator: smoothed-bootstrap features (W2) -> call sequences (W3).

gen            default sampler settings (h=1.5, tail cap 1.0) + default call model
gen_h0         h=0: sampled features are exact training rows (equals w3_calls; plumbing check)
gen_h05 / gen_h1 / gen_h2   bandwidth sweep with the tail cap
gen_nocap      default h without the tail cap (the cap was tuned on these splits; see SAMPLER_NOTES.md)
gen_hazard     default sampler; compaction decided by the free-running utilization hazard
"""
from __future__ import annotations

from agentgen.sessions.generate import fit, generate_sessions
from agentgen.sessions.types import to_unified

from .registry import register

_fit: dict = {}


def _model(train_df, **sampler_kw):
    key = tuple(sorted(sampler_kw.items()))
    if _fit.get("train") is not train_df:
        _fit.clear()
        _fit["train"] = train_df
    if key not in _fit:
        _fit[key] = fit(train_df, sampler_kw=sampler_kw)
    return _fit[key]


def _run(train_df, n_sessions, seed, compaction="auto", **sampler_kw):
    m = _model(train_df, **sampler_kw)
    return to_unified(generate_sessions(m, n_sessions, seed=seed, compaction=compaction), validate=False)


@register("gen")
def gen(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed)


@register("gen_h0")
def gen_h0(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, h=0.0)


@register("gen_h05")
def gen_h05(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, h=0.5)


@register("gen_h1")
def gen_h1(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, h=1.0)


@register("gen_h2")
def gen_h2(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, h=2.0)


@register("gen_nocap")
def gen_nocap(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, tail_cap=None)


@register("gen_hazard")
def gen_hazard(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, compaction="hazard")
