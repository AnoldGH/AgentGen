#!/usr/bin/env bash
# Generic Slurm array job: array task k runs line k+1 of a units file (one shell command per line).
# Submitted by cluster/submit.sh; can also be used by hand:
#   sbatch --array=0-9 --mem=8G --time=01:00:00 cluster/run_units.sbatch cluster/units/decision_light.txt
#SBATCH --job-name=agentgen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=cluster/logs/%x_%A_%a.out
set -euo pipefail
UNITS="${1:?usage: run_units.sbatch <units file>}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1090
source "${AGENTGEN_VENV:-.venv}/bin/activate"
export MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MPLBACKEND=Agg PYTHONUNBUFFERED=1
LINE=$(( ${SLURM_ARRAY_TASK_ID:?not an array task} + 1 ))
CMD=$(sed -n "${LINE}p" "$UNITS")
[[ -n "$CMD" ]] || { echo "no unit at line $LINE of $UNITS"; exit 0; }
echo "[$(date -Is)] host=$(hostname) unit=$LINE: $CMD"
START=$SECONDS
bash -c "$CMD"
echo "[$(date -Is)] done in $(( SECONDS - START )) s"
