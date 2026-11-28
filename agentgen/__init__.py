"""AgentGen core package."""
import os as _os

# Anaconda here lacks libiomp5md.dll: the first BLAS call crashes unless MKL runs sequentially.
_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
