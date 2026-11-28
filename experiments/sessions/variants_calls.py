"""W3 variants: the call-sequence generator evaluated IN ISOLATION from the feature sampler.

Each variant fits ``agentgen.sessions.calls`` on the training developers, draws ``n_sessions``
training sessions with replacement (exactly what the ``replay`` anchor does) and feeds their
EXACT feature rows to ``CallModel.generate``. Whatever separates a variant from ``replay`` is
therefore the call generator's error alone.

w3_calls            the kept design (see CALLS_NOTES.md); alias of one of the rows below
w3_pooled           pooled residual tables, AR(1) copula on consecutive residuals
w3_pooled_iid       same, independent residuals
w3_knn              residuals resampled from the 5 nearest training sessions (the row itself excluded)
w3_pooled_nodur     w3_pooled without duration matching (ablation)
w3_pooled_hazard    w3_pooled, the requested number of compactions ignored: the utilization hazard
                    runs free (calibration check of the hazard)
w3_knn_hazard       same for the knn design
"""
from __future__ import annotations

import numpy as np

from agentgen.sessions import phi
from agentgen.sessions.calls import fit_calls
from agentgen.sessions.types import Session, to_unified

from .registry import register

_fit: dict = {}


def model_for(train_df, **kw):
    key = tuple(sorted(kw.items()))
    if _fit.get("train") is not train_df:
        _fit.clear()
        _fit["train"] = train_df
    if key not in _fit:
        _fit[key] = fit_calls(train_df, **kw)
    return _fit[key]


def generate_from_rows(model, feats, rng, compaction="auto", tag="w3") -> list:
    """One generated session per row of ``feats`` (a ``phi.session_features`` frame)."""
    cols = [c for c in phi.FEATURES if c in feats]
    rows = feats[cols].to_dict("records")
    sids = feats["session_id"].to_numpy() if "session_id" in feats else np.arange(len(feats))
    out = []
    for i, x in enumerate(rows):
        calls = model.generate(x, rng, compaction=compaction)
        out.append(Session(id=f"{tag}-{i}", parent_id=None, start_offset_s=0.0, features=x, calls=calls,
                           provenance={"row": sids[i], "source": "gen:" + tag}))
    return out


def _run(train_df, n_sessions, seed, compaction="auto", tag="w3", **kw):
    model = model_for(train_df, **kw)
    rng = np.random.default_rng(seed)
    f = model.train_features
    pick = rng.integers(0, len(f), n_sessions)
    return to_unified(generate_from_rows(model, f.iloc[pick], rng, compaction, tag), validate=False)


@register("w3_pooled")
def w3_pooled(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, design="pooled", ar=True)


@register("w3_pooled_iid")
def w3_pooled_iid(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, design="pooled", ar=False)


@register("w3_knn")
def w3_knn(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, design="knn", loo=True)


@register("w3_pooled_nodur")
def w3_pooled_nodur(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, design="pooled", ar=True, match_duration=False)


@register("w3_pooled_hazard")
def w3_pooled_hazard(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, compaction="hazard", design="pooled", ar=True)


@register("w3_knn_hazard")
def w3_knn_hazard(train_df, n_sessions, seed):
    return _run(train_df, n_sessions, seed, compaction="hazard", design="knn", loo=True)


@register("w3_calls")
def w3_calls(train_df, n_sessions, seed):
    """The kept design: pooled residual tables + AR(1) copula, requested compaction count realized."""
    return _run(train_df, n_sessions, seed, design="pooled", ar=True)
