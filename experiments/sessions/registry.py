"""Variant registry for ``experiments.sessions.evaluate``.

A variant is a function ``(train_df, n_sessions, seed) -> unified DataFrame | list[Session]``:
fit on the training developers' requests, return ``n_sessions`` synthetic (root) sessions.
Register it from any module named ``experiments/sessions/variants_*.py``:

    from .registry import register

    @register("w2_boot")
    def w2_boot(train_df, n_sessions, seed):
        ...

``load_all()`` imports every such module, so nothing else has to be edited.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Callable

VARIANTS: dict[str, Callable] = {}


def register(name: str):
    def deco(fn):
        if name in VARIANTS and VARIANTS[name] is not fn:
            raise ValueError(f"variant {name!r} registered twice")
        VARIANTS[name] = fn
        return fn
    return deco


def load_all() -> dict[str, Callable]:
    for p in sorted(Path(__file__).parent.glob("variants_*.py")):
        importlib.import_module(f"{__package__}.{p.stem}")
    return VARIANTS
