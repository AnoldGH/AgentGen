#!/usr/bin/env bash
# One-time environment setup on the cluster login node. Run from the repository root:
#   bash cluster/setup_env.sh
# Creates a virtual environment in .venv (override with AGENTGEN_VENV). If the cluster
# provides Python through modules, load a Python 3.11 module first (e.g. `module load python/3.11`).
set -euo pipefail
VENV="${AGENTGEN_VENV:-.venv}"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info[:2] >= (3, 10), sys.version' \
  || { echo "Need Python >= 3.10 (developed on 3.11). Load a module or set PYTHON=..."; exit 1; }
"$PY" -m venv "$VENV"
# shellcheck disable=SC1090
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r cluster/requirements.txt
python - <<'PY'
import numpy, pandas, pyarrow, scipy, matplotlib, yaml
print("ok:", numpy.__version__, pandas.__version__, pyarrow.__version__, scipy.__version__, matplotlib.__version__)
PY
echo "Environment ready in $VENV. Next: bash cluster/check_data.sh"
