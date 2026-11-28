"""Section 1: agentic vs. chat workload characterization."""
import os as _os

# The local Anaconda install lacks libiomp5md.dll, so threaded MKL crashes
# (0xc06d007e) on the first BLAS call. Sequential MKL avoids loading it.
_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
