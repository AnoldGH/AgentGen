"""AgentGen v0 prototype generators (Section 3 ladder G1-G5).

G1  naive.NaiveGenerator            i.i.d. session resampling + Poisson arrivals
G2+ pipeline.AgentGen.level("G2")   skeleton / archetypes / clients / gaps+compaction
"""
import os as _os

_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")  # MKL matmul crash on this machine

from .naive import NaiveGenerator
from .pipeline import LADDER, AgentGen

__all__ = ["NaiveGenerator", "AgentGen", "LADDER"]
