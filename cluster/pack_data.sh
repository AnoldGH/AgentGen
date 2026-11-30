#!/usr/bin/env bash
# Run on the machine that HAS the data (repository root). Packs the traces the cluster
# experiments need into one archive to copy over, e.g.:
#   bash cluster/pack_data.sh && scp agentgen_data.tar <user>@<login-node>:<repo>/
# On the cluster:  tar -xf agentgen_data.tar   (recreates data/processed/)
set -euo pipefail
files=(data/processed/tracelab.parquet data/processed/copilot_azure_sample.parquet data/processed/weka_full.parquet)
[[ "${WITH_FULL_COPILOT:-0}" == "1" ]] && files+=(data/processed/copilot_azure.parquet)
tar -cf agentgen_data.tar "${files[@]}" data/processed/STATUS.md
ls -lh agentgen_data.tar
