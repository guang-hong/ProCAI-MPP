#!/usr/bin/env bash
# Sequential execution on a workstation or allocated compute node.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source scripts/datasets.sh
stage="${1:-finetune}"
if (( $# )); then shift; fi
case "$stage" in
  prepare|pipeline|finetune) ;;
  *)
    echo 'Usage: bash evaluate_all.sh [prepare|pipeline|finetune] [fine-tuning options]'
    echo 'Set DATASETS="ESOL Freesolv" for a subset. DRY_RUN=1 prints commands.'
    [[ "$stage" == help || "$stage" == --help ]] || exit 2
    exit 0 ;;
esac
select_datasets
for name in "${selected_datasets[@]}"; do
  printf '\n=== %s | %s ===\n' "$stage" "$name"
  bash scripts/run.sh "$stage" "$name" "$@"
done
