"""Synthetic agentic sessions (see CONTRACT_sessions.md and PLAN_sessions.md).

    types   Session / Call, from_unified, to_unified
    phi     session_features (x_s), Level 1/2 metrics, novelty, anchors, decision rule
"""
import os as _os

_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

from . import phi  # noqa: E402
from .phi import FEATURES, compare, session_features  # noqa: E402
from .types import Call, Session, from_unified, to_unified  # noqa: E402

__all__ = ["phi", "FEATURES", "compare", "session_features", "Call", "Session", "from_unified", "to_unified"]
