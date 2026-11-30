#!/usr/bin/env bash
# Slurm job that runs ONE command given as arguments (used for prepare and report steps).
#SBATCH --job-name=agentgen-step
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=cluster/logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1090
source "${AGENTGEN_VENV:-.venv}/bin/activate"
export MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MPLBACKEND=Agg PYTHONUNBUFFERED=1
echo "[$(date -Is)] host=$(hostname): $*"
"$@"
echo "[$(date -Is)] done"
