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
from .calls import CallModel, fit_calls
from .sampler import Sampler, fit_sampler
from .types import Session


@dataclass
class Model:
    sampler: Sampler
    calls: CallModel
    meta: dict = field(default_factory=dict)


def fit(train_df: pd.DataFrame, sampler_kw: dict | None = None, calls_kw: dict | None = None) -> Model:
    """Fit both stages on a unified per-request frame (see CONTRACT.md)."""
    sampler_kw = dict(sampler_kw or {})
    calls_kw = dict(calls_kw or {})
    feats = phi.session_features(train_df, extra=True, engine="closed")
    return Model(sampler=fit_sampler(feats, **sampler_kw), calls=fit_calls(train_df, **calls_kw),
                 meta={"n_train_sessions": int(len(feats)), "sampler_kw": sampler_kw, "calls_kw": calls_kw})


def generate_sessions(model: Model, n: int, cond=None, seed: int = 0, weights=None, h: float | None = None,
                      compaction: str = "auto", tag: str = "gen") -> list[Session]:
    """``n`` root sessions. ``weights``: per-training-row sampling weights (target steering, W6).

    ``compaction="auto"`` realises the sampled number of compactions; ``"hazard"`` lets the
    utilization hazard decide. ``cond`` is reserved for conditioning by workload bucket.
    """
    if cond is not None:
        raise NotImplementedError("conditioning is added with target reweighting (W6)")
    rng = np.random.default_rng(seed)
    x = model.sampler.sample(n, rng, weights=weights, h=h)
    cols = [c for c in phi.FEATURES if c in x]
    rows = x[cols].to_dict("records")
    prov = x["provenance"].tolist() if "provenance" in x else [{}] * len(x)
    out = []
    for i, xs in enumerate(rows):
        calls = model.calls.generate(xs, rng, compaction=compaction)
        p = dict(prov[i]) if isinstance(prov[i], dict) else {}
        p["fill"] = None
        out.append(Session(id=f"{tag}-{seed}-{i}", parent_id=None, start_offset_s=0.0, features=xs,
                           calls=calls, provenance=p))
    return out
