"""Complete generator: skeleton -> side calls -> fan-out -> prefix fill (INTEGRATION_NOTES.md).

On a source with parent links and hash ids (``--source weka_full``) the model is fitted with
``fit(train, pool_df=train)``: skeleton, side calls, fan-out model, child model and fill pool all
come from the TRAINING roots of the split (profile "native"). On any other source the skeleton is
fitted on the training frame and the structure stages on the whole Weka release (profile
"transfer"; the held-out data is another trace, so nothing leaks).

full            the profile's defaults (native: side calls + fan-out + matched fill; transfer: fill only)
full_simfill    ablation: every session takes the simulated growing chain
full_randfill   ablation: pattern of a random pool session instead of a near one
full_nearfill   ablation: ``fill.match`` as it is (one of the 5 nearest, whatever call types it has)
full_nofanout   ablation: no children
full_noside     ablation: no side calls (roots and children are main chains only)
full_main       skeleton of the profile alone (native: main chains of roots; no side, fan-out, fill)
full_fan_spawn / full_fan_count / full_fan_exact   fan-out conditioned on x_s["children"] (default: the model alone)
full_nogaps     joined spawns keep their sampled call; the parent's later calls are delayed instead
full_widesampler   native profile with the sampler defaults tuned on TraceLab (k=20, h=1.5)
full_fanout     transfer profile with the Weka fan-out model switched on (assumption A1)
full_fanout_nofill   the same without hash ids (scored with the closed-form engine: the ids of Weka-shaped
                children on 2,000 roots need more memory than a 32 GB machine has to spare)
full_fanout_agent   same, spawns anchored on calls whose tool category is "agent"
full_side       transfer profile with Weka-like side calls injected
"""
from __future__ import annotations

from agentgen.sessions.generate import _has_parents, fit, generate_sessions
from agentgen.sessions.types import to_unified

from .registry import register

_fit: dict = {}
_pool: dict = {}


def _model(train_df, **sampler_kw):
    key = tuple(sorted(sampler_kw.items()))
    if _fit.get("train") is not train_df:
        _fit.clear()
        _fit["train"] = train_df
    if key not in _fit:
        if _has_parents(train_df):
            _fit[key] = fit(train_df, pool_df=train_df, sampler_kw=sampler_kw)
        else:
            if "df" not in _pool:
                from .evaluate import load
                _pool["df"] = load("weka_full")
            _fit[key] = fit(train_df, pool_df=_pool["df"], sampler_kw=sampler_kw)
    return _fit[key]


def _run(train_df, n_sessions, seed, sampler_kw=None, **kw):
    m = _model(train_df, **(sampler_kw or {}))
    return to_unified(generate_sessions(m, n_sessions, seed=seed, **kw), validate=False)


def _variant(name, **kw):
    @register(name)
    def fn(train_df, n_sessions, seed):
        return _run(train_df, n_sessions, seed, **kw)
    fn.__name__ = name
    return fn


_variant("full")
_variant("full_simfill", fill="simulated")
_variant("full_randfill", fill="random")
_variant("full_nofanout", fanout=False)
_variant("full_noside", side=False)
_variant("full_main", side=False, fanout=False, fill=False)
_variant("full_nearfill", fill="nearest")
_variant("full_fan_spawn", fanout_cond="spawn")
_variant("full_fan_count", fanout_cond="count")
_variant("full_fan_exact", fanout_cond="exact")
_variant("full_nogaps", fanout_gaps=False)
_variant("full_widesampler", sampler_kw={"k": 20, "h": 1.5})
_variant("full_fanout", fanout=True)
_variant("full_fanout_nofill", fanout=True, fill=False)
_variant("full_fanout_agent", fanout=True, fanout_anchor="agent")
_variant("full_side", side=True)
