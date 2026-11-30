#!/usr/bin/env bash
# Verify that the processed traces the experiments read are present.
# Data directory: $AGENTGEN_DATA, default data/processed under the repository root.
set -euo pipefail
DATA="${AGENTGEN_DATA:-data/processed}"
need=(tracelab.parquet copilot_azure_sample.parquet weka_full.parquet)
optional=(copilot_azure.parquet)
missing=0
for f in "${need[@]}"; do
  if [[ -f "$DATA/$f" ]]; then printf "found    %s (%s)\n" "$f" "$(du -h "$DATA/$f" | cut -f1)"
  else printf "MISSING  %s\n" "$f"; missing=1; fi
done
for f in "${optional[@]}"; do
  if [[ -f "$DATA/$f" ]]; then printf "found    %s (%s, optional)\n" "$f" "$(du -h "$DATA/$f" | cut -f1)"
  else printf "absent   %s (optional)\n" "$f"; fi
done
exit $missing
