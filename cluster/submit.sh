#!/usr/bin/env bash
# Submit the presentation experiments as Slurm array jobs. Run from the repository root on the login node:
#
#   bash cluster/submit.sh decision     # decision agreement + what-if steering   (46 units)
#   bash cluster/submit.sh enrich       # enrichment learning curves, coverage, mix (2 prepare + 258 units)
#   bash cluster/submit.sh all
#   bash cluster/submit.sh status       # how many unit result files exist
#
# Settings (environment variables):
#   PARTITION   Slurm partition              (required unless the cluster has a default)
#   ACCOUNT     Slurm account                (optional)
#   MAXPAR      max array tasks at once      (default 40)
#   AGENTGEN_VENV   virtual environment      (default .venv)
#   AGENTGEN_DATA   processed-trace directory (default data/processed)
#   EXTRA_SBATCH    extra sbatch options, e.g. "--qos=normal"
#
# Units skip themselves when their result file already exists, so re-running a stage after
# failures only redoes what is missing. Each stage ends with a report job that runs whatever
# the outcome of the units (afterany) and writes tables, figures in presentation/figs/ and notes.
set -euo pipefail
STAGE="${1:-}"
MAXPAR="${MAXPAR:-40}"
cd "$(dirname "$0")/.."
mkdir -p cluster/logs cluster/units

# shellcheck disable=SC1090
source "${AGENTGEN_VENV:-.venv}/bin/activate"
export MKL_THREADING_LAYER=SEQUENTIAL MPLBACKEND=Agg

COMMON=()
[[ -n "${PARTITION:-}" ]] && COMMON+=(--partition="$PARTITION")
[[ -n "${ACCOUNT:-}" ]] && COMMON+=(--account="$ACCOUNT")
# shellcheck disable=SC2206
[[ -n "${EXTRA_SBATCH:-}" ]] && COMMON+=(${EXTRA_SBATCH})
EXPORTS="ALL"

submit() { sbatch --parsable --export="$EXPORTS" "${COMMON[@]}" "$@"; }

# submit_array <name> <units file> <mem> <time> [dependency]
submit_array() {
  local name="$1" file="$2" mem="$3" time="$4" dep="${5:-}"
  local n; n=$(grep -c . "$file" || true)
  if [[ "$n" -eq 0 ]]; then echo "  $name: no units" >&2; return 0; fi
  local args=(--job-name="$name" --array="0-$((n - 1))%${MAXPAR}" --mem="$mem" --time="$time")
  [[ -n "$dep" ]] && args+=(--dependency="$dep")
  local id; id=$(submit "${args[@]}" cluster/run_units.sbatch "$file")
  echo "  $name: $n units, job $id" >&2
  echo "$id"
}

join_deps() { local IFS=:; local ids=("$@"); [[ ${#ids[@]} -gt 0 ]] && echo "afterany:${ids[*]}" || true; }

decision() {
  echo "decision experiments"
  python -m experiments.sessions.decision.run_all --list-units > cluster/units/decision_all.txt
  grep -v weka cluster/units/decision_all.txt > cluster/units/decision_light.txt || true
  grep weka cluster/units/decision_all.txt > cluster/units/decision_heavy.txt || true
  local ids=()
  local v; v=$(submit --job-name=dec-validate --mem=8G --time=00:30:00 cluster/run_cmd.sbatch \
                 python -m experiments.sessions.decision.validate); echo "  dec-validate: job $v"; ids+=("$v")
  local a; a=$(submit_array dec-light cluster/units/decision_light.txt 8G 01:00:00);  [[ -n "$a" ]] && ids+=("$a")
  local b; b=$(submit_array dec-heavy cluster/units/decision_heavy.txt 24G 01:30:00); [[ -n "$b" ]] && ids+=("$b")
  local r; r=$(submit --job-name=dec-report --mem=8G --time=00:30:00 --dependency="$(join_deps "${ids[@]}")" \
                 cluster/run_cmd.sbatch python -m experiments.sessions.decision.report)
  echo "  dec-report: job $r (runs after the units)"
}

enrich() {
  echo "enrichment experiments"
  python -m experiments.sessions.enrich.units --stage prepare > cluster/units/enrich_prepare.txt
  python -m experiments.sessions.enrich.units --stage main --missing > cluster/units/enrich_main.txt \
    || python -m experiments.sessions.enrich.units --stage main > cluster/units/enrich_main.txt
  local p; p=$(submit_array enr-prepare cluster/units/enrich_prepare.txt 8G 00:30:00)
  local dep=""; [[ -n "$p" ]] && dep="afterok:$p"
  local m; m=$(submit_array enr-main cluster/units/enrich_main.txt 8G 02:00:00 "$dep")
  local ids=(); [[ -n "$m" ]] && ids+=("$m")
  local rdep; rdep=$(join_deps "${ids[@]}")
  local args=(--job-name=enr-report --mem=8G --time=00:30:00)
  [[ -n "$rdep" ]] && args+=(--dependency="$rdep")
  local r; r=$(submit "${args[@]}" cluster/run_cmd.sbatch python -m experiments.sessions.enrich.report)
  echo "  enr-report: job $r (runs after the units)"
}

status() {
  echo "decision: $(find experiments/sessions/decision/out -name 'split_*.parquet' -not -path '*quick*' 2>/dev/null | wc -l) of $(python -m experiments.sessions.decision.run_all --list-units | wc -l) unit files"
  echo "enrich:   $(python -m experiments.sessions.enrich.units --stage main --missing 2>/dev/null | wc -l) units missing of $(python -m experiments.sessions.enrich.units --stage main | wc -l)"
  command -v squeue >/dev/null && squeue -u "$USER" -o "%.12i %.14j %.8T %.10M %.6D %R" | head -30 || true
}

case "$STAGE" in
  decision) decision ;;
  enrich)   enrich ;;
  all)      decision; enrich ;;
  status)   status ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
