#!/usr/bin/env bash
# Each trial receives a separate allocation. Set DRY_RUN=1 to inspect all jobs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-help}" in
  prototypes)
    shift
    for n in 4 8 16 32; do
      bash scripts/submit.sh pretrain --num_prototypes "$n" "$@"
    done
    ;;
  objectives)
    shift
    for task in as sg phy; do
      bash scripts/submit.sh pretrain --tasks "$task" "$@"
    done
    bash scripts/submit.sh pretrain --tasks as sg "$@"
    bash scripts/submit.sh pretrain --tasks as phy "$@"
    bash scripts/submit.sh pretrain --tasks sg phy "$@"
    ;;
  schedules)
    dataset="${2:?Supply a dataset name, e.g. ESOL}"
    shift 2
    for scheduler in none cos; do
      bash scripts/submit.sh finetune "$dataset" --schedule_method "$scheduler" "$@"
    done
    ;;
  *)
    echo 'Usage: bash scripts/sweep.sh prototypes|objectives [pretrain options]'
    echo '       bash scripts/sweep.sh schedules DATASET [finetune options]'
    [[ "${1:-help}" == help || "${1:-}" == --help ]] || exit 2
    ;;
esac
