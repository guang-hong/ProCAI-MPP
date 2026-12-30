#!/usr/bin/env bash
# Use from a compute node or via scripts/submit.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-python}"
data="${DATASET_DIR:-dataset}"
pcqm="${PCQM_ROOT:-$data/pcqm4m}"
weights="${WEIGHT_DIR:-model_weight}"
stage="${1:-help}"
if (( $# )); then shift; fi
gap=""
case "${WITH_GAP:-1}" in
  1) gap=--with_gap ;;
  0) ;;
  *) echo 'WITH_GAP must be 0 or 1' >&2; exit 2 ;;
esac

run_python() {
  printf '+ %q' "$python_bin"
  printf ' %q' "$@"
  printf '\n'
  if [[ "${DRY_RUN:-0}" != 1 ]]; then
    "$python_bin" "$@"
  fi
}

case "$stage" in
  preprocess)
    run_python data_process.py --dataset_root "$pcqm" --with_no_bond ${gap:+"$gap"} \
      --cpu_num "${SLURM_CPUS_PER_TASK:-${CPUS:-1}}" --chunk_size "${CHUNK_SIZE:-30000}" "$@"
    ;;
  vocab)
    run_python build_scaffold_vocab.py --dataset_root "$pcqm" --with_no_bond ${gap:+"$gap"} "$@"
    ;;
  pretrain)
    run_python pretrain_procai.py --data_root "$pcqm" ${gap:+"$gap"} "$@"
    ;;
  fingerprints|conformers|graphs|prepare|finetune|pipeline)
    dataset="${1:?Supply a dataset name, e.g. ESOL}"
    shift
    source scripts/datasets.sh
    validate_dataset "$dataset"
    args=(--dataset_dir "$data" --dataset "$dataset")
    mmff=(--max_attempts "${MMFF_ATTEMPTS:-5000}" --workers "${CPUS:-${SLURM_CPUS_PER_TASK:-1}}")
    case "$stage" in
      fingerprints) run_python pretrains_data.py "${args[@]}" --weight_dir "$weights" "$@" ;;
      conformers) run_python generate_finetune_conformer.py "${args[@]}" "${mmff[@]}" "$@" ;;
      graphs) run_python finetune_data_process.py "${args[@]}" "$@" ;;
      prepare|pipeline)
        if [[ "$stage" == prepare && $# -gt 0 ]]; then
          echo 'Use an individual preparation stage to pass extra flags.' >&2
          exit 2
        fi
        run_python pretrains_data.py "${args[@]}" --weight_dir "$weights"
        run_python generate_finetune_conformer.py "${args[@]}" "${mmff[@]}" --mode MMFF
        run_python finetune_data_process.py "${args[@]}"
        if [[ "$stage" == pipeline ]]; then
          run_python run_finetune.py "${args[@]}" --weight_dir "$weights" "$@"
        fi
        ;;
      finetune) run_python run_finetune.py "${args[@]}" --weight_dir "$weights" "$@" ;;
    esac
    ;;
  *)
    echo 'Usage: bash scripts/run.sh {preprocess|vocab|pretrain} [options]'
    echo '       bash scripts/run.sh {prepare|fingerprints|conformers|graphs|finetune|pipeline} DATASET [options]'
    [[ "$stage" == help || "$stage" == --help ]] || exit 2
    ;;
esac
