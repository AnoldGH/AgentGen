"""Session generator: sampled feature vectors -> call sequences (-> fan-out, prefix fill: later items).

    model = fit(train_df)
    sessions = generate_sessions(model, n, seed=0)

Stages
  1. ``sampler``  smoothed bootstrap of the per-session feature vector x_s        (W2)
  2. ``calls``    call sequence realising x_s                                      (W3)
  3. fan-out and prefix structure are attached by later work items (W4, W5); until then
     sessions have no ``hash_ids`` and the cache metrics use logical chains.

Sessions carry relative timing only; absolute start times belong to the arrival/scheduling half.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import phi
from . import target as _target
from .calls import CallModel, fit_calls
from .sampler import Sampler, fit_sampler
from .types import Session


@dataclass
class Model:
    sampler: Sampler
    calls: CallModel
    meta: dict = field(default_factory=dict)
    features: pd.DataFrame | None = None   # training x_s rows in sampler order: what targets and buckets are solved on


def fit(train_df: pd.DataFrame, sampler_kw: dict | None = None, calls_kw: dict | None = None) -> Model:
    """Fit both stages on a unified per-request frame (see CONTRACT.md)."""
    sampler_kw = dict(sampler_kw or {})
    calls_kw = dict(calls_kw or {})
    feats = phi.session_features(train_df, extra=True, engine="closed")
    return Model(sampler=fit_sampler(feats, **sampler_kw), calls=fit_calls(train_df, **calls_kw),
                 meta={"n_train_sessions": int(len(feats)), "sampler_kw": sampler_kw, "calls_kw": calls_kw},
                 features=feats.reset_index(drop=True))


def pilot(model: Model, level: str = "rows", k: int | None = None, seed: int = 987654321, h: float | None = None,
          compaction: str = "auto") -> pd.DataFrame:
    """Realised rows per donor for calibrated targets (``target.solve_weights(pilot=...)``).

    ``level="rows"``: ``k`` (default 8) unweighted smoothed-bootstrap draws per training row on
    average. ``level="sessions"``: ``k`` (default 2) generated sessions per training row on
    average, features recomputed from their calls by ``phi.session_features``. Both carry
    ``donor``. Cached on the model (``meta["pilot"]``); the seed differs from generation seeds.
    """
    if level not in ("rows", "sessions"):
        raise ValueError(level)
    k = (8 if level == "rows" else 2) if k is None else int(k)
    key = (level, k, seed, h, compaction if level == "sessions" else None)
    cache = model.meta.setdefault("pilot", {})
    if key not in cache:
        m = k * model.sampler.n
        if level == "rows":
            cache[key] = model.sampler.sample(m, np.random.default_rng(seed), h=h).drop(columns="provenance")
        else:
            from .types import to_unified
            pos = {r: i for i, r in enumerate(model.sampler.ids)}
            parts = []
            for j, a in enumerate(range(0, m, 2000)):          # in batches: Session objects are heavy
                ss = generate_sessions(model, min(2000, m - a), seed=seed + j, h=h, compaction=compaction, tag="pilot")
                g = phi.session_features(to_unified(ss, validate=False), extra=True, engine="closed")
                donor = {s_.id: pos[s_.provenance["row"]] for s_ in ss}
                g["donor"] = g["session_id"].map(donor).to_numpy()
                parts.append(g.drop(columns=[c for c in ("client_id", "parent_session_id") if c in g]))
            cache[key] = pd.concat(parts, ignore_index=True)
    return cache[key]


def generate_sessions(model: Model, n: int, cond=None, seed: int = 0, weights=None, h: float | None = None,
                      compaction: str = "auto", tag: str = "gen", target=None, cond_mode: str = "donor",
                      min_ess: float | None = None, calibrate: str | None = None) -> list[Session]:
    """``n`` root sessions. ``weights``: per-training-row sampling weights.

    Steering (W6, ``target.py``; all of it only changes WHICH training rows are drawn as donors):
    ``target``  a ``target.Target`` (or constraint, list, spec): the weights are solved by
                ``target.solve_weights`` on ``model.features``, starting from ``weights``.
    ``cond``    a bucket (``"calls > 50"``, ``{"duration_s": (600, 3600)}``, ``target.Bucket``):
                donors are restricted to the bucket. ``cond_mode="donor"`` stops there (the
                perturbed row may leave a bucket defined on a perturbed feature);
                ``cond_mode="reject"`` also redraws sampled rows that left the bucket.
    ``calibrate`` ``None``: the target holds on the weighted training rows. ``"rows"`` /
                ``"sessions"``: it is imposed on what the donors turn into (``pilot``), which
                removes the blur of the bootstrap / the bias of the call model on that statistic.
    A target or bucket that is outside the data or leaves fewer than ``min_ess`` effective donors
    raises ``target.TargetError``. Each session's provenance records ``target`` and ``cond``.

    ``compaction="auto"`` realises the sampled number of compactions; ``"hazard"`` lets the
    utilization hazard decide.
    """
    if cond_mode not in ("donor", "reject"):
        raise ValueError(cond_mode)
    steer = {}
    if cond is not None or target is not None:
        if model.features is None:
            raise ValueError("model.features is missing: refit with generate.fit to use cond / target")
        pil = pilot(model, calibrate, h=h, compaction=compaction) if calibrate and target is not None else None
        weights, _ = _target.resolve_weights(model.features, target=target, cond=cond, weights=weights, min_ess=min_ess,
                                             pilot=pil)
        if target is not None:
            steer["target"] = _target._as_target(target).describe()
        if cond is not None:
            steer["cond"] = _target.bucket_label(cond)
    rng = np.random.default_rng(seed)
    if cond is not None and cond_mode == "reject":
        x, _ = _target.sample_in_bucket(model.sampler, n, rng, cond, model.features, weights=weights, h=h)
    else:
        x = model.sampler.sample(n, rng, weights=weights, h=h)
    cols = [c for c in phi.FEATURES if c in x]
    rows = x[cols].to_dict("records")
    prov = x["provenance"].tolist() if "provenance" in x else [{}] * len(x)
    out = []
    for i, xs in enumerate(rows):
        calls = model.calls.generate(xs, rng, compaction=compaction)
        p = dict(prov[i]) if isinstance(prov[i], dict) else {}
        p["fill"] = None
        p.update(steer)
        out.append(Session(id=f"{tag}-{seed}-{i}", parent_id=None, start_offset_s=0.0, features=xs,
                           calls=calls, provenance=p))
    return out
