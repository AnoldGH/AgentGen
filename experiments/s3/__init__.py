"""Section 3: early design experiments (generator ladder, archetype study)."""
import os as _os

# This machine's MKL BLAS crashes on matmul (WinError 0xc06d007e) unless MKL runs
# sequentially; it must be set before numpy is first imported.
_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
