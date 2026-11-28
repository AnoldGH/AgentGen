"""Section 2: ServeGen-is-insufficient experiments.

Environment workaround: this anaconda install lacks libiomp5md.dll, so MKL's
default (Intel OpenMP) threading layer fails on the first BLAS call with a Windows
delay-load fault (0xc06d007e, exit 127). Selecting the sequential layer avoids it.
It must be set before numpy is first imported, which is why it lives here.
"""
import os as _os

_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
