#!/usr/bin/env bash
# Submit one stage, or fan out across the eight independent downstream datasets.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
stage="${1:-help}"
if (( $# )); then shift; fi
case "$stage" in
  prepare-all|finetune-all|pipeline-all)
    source scripts/datasets.sh
    select_datasets
    for dataset in "${selected_datasets[@]}"; do
      bash scripts/submit.sh "${stage%-all}" "$dataset" "$@"
    done
    exit 0
    ;;
  help|--help)
    bash scripts/run.sh help
    echo 'Use scripts/submit.sh with the same arguments, or prepare-all, finetune-all, pipeline-all.'
    exit 0
    ;;
  preprocess|vocab|pretrain) job="procai-$stage" ;;
  prepare|fingerprints|conformers|graphs|finetune|pipeline)
    job="procai-$stage-${1:?Supply a dataset name, e.g. ESOL}" ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac

resources=(--export=ALL)
cpus=1
case "$stage" in
  preprocess) cpus=10 ;;
  pretrain|finetune|pipeline) resources+=(--gres="${GRES:-gpu:1}") ;;
esac
if [[ -n "${TIME_LIMIT:-}" ]]; then resources+=(--time="$TIME_LIMIT"); fi
if [[ -n "${MEM:-}" ]]; then resources+=(--mem="$MEM"); fi
if [[ -n "${ACCOUNT:-}" ]]; then resources+=(--account="$ACCOUNT"); fi
if [[ -n "${AFTER_OK:-}" ]]; then resources+=(--dependency="afterok:$AFTER_OK"); fi
# Preview with the CPU allocation that the job will receive.
SLURM_CPUS_PER_TASK="${CPUS:-$cpus}" DRY_RUN=1 bash scripts/run.sh "$stage" "$@"
export PYTHON="${PYTHON:-$(command -v python)}"
cmd=(sbatch --partition="${PARTITION:-gpu}" --cpus-per-task="${CPUS:-$cpus}"
     "${resources[@]}" --job-name="$job" --output='log/%x-%j.out' --error='log/%x-%j.err'
     scripts/job.slurm "$stage" "$@")
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  mkdir -p log
  "${cmd[@]}"
fi
