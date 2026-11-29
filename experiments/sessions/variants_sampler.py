"""W2 variant for the shared harness.

w2_donor  x_s sampled by ``agentgen.sessions.sampler`` (default k, h), each realised as the
          UNCHANGED call sequence of its donor session. The call-sequence generator (W3) and the
          trajectory fill (W5) do not exist yet, so on the per-call metrics this variant is replay
          by construction; it is here to exercise the plumbing end to end (features -> sampler ->
          provenance -> sessions) and to give W3 the hook: replace ``_realise``. The feature-space
          evaluation of the sampled x_s themselves is ``experiments/sessions/sampler_eval.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agentgen.sessions import phi
from agentgen.sessions.sampler import fit_sampler

from .registry import register

_fit: dict = {}


def sample_features(train_df: pd.DataFrame, n_sessions: int, seed: int, **kw) -> pd.DataFrame:
    """Sampled x_s for the training frame (fit cached on the frame's identity)."""
    key = tuple(sorted(kw.items()))
    if _fit.get("train") is not train_df or _fit.get("key") != key:
        feats = phi.session_features(train_df, extra=True, engine="closed")
        _fit.update(train=train_df, key=key, sampler=fit_sampler(feats, **kw))
    return _fit["sampler"].sample(n_sessions, np.random.default_rng(seed))


def _realise(train_df: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    d = train_df.sort_values(["session_id", "req_idx"], kind="stable")
    idx = pd.Series(np.arange(len(d))).groupby(d["session_id"].astype(object).to_numpy(), sort=True).indices
    rows = [idx[p["row"]] for p in x["provenance"]]
    out = d.iloc[np.concatenate(rows)].copy().reset_index(drop=True)
    tag = np.repeat(np.arange(len(rows)), [len(r) for r in rows]).astype(str).astype(object)
    out["source_session"] = out["session_id"].astype(str).to_numpy().astype(object)
    out["session_id"] = "w2-" + tag + "|" + out["source_session"]
    out["t_abs"] = np.nan
    out["client_id"] = None
    out["source"] = "w2_donor"
    return out


@register("w2_donor")
def w2_donor(train_df, n_sessions, seed):
    return _realise(train_df, sample_features(train_df, n_sessions, seed))
