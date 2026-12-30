#!/usr/bin/env bash
# Shared by the local batch runner and the Slurm submission scripts.
all_datasets=(BBBP BACE clintox sider TOX21 ESOL Freesolv Lipophilicity)

validate_dataset() {
  local known
  for known in "${all_datasets[@]}"; do
    if [[ "$1" == "$known" ]]; then return 0; fi
  done
  echo "Unknown dataset: $1 (case-sensitive)" >&2
  return 2
}

select_datasets() {
  local item seen=" "
  if [[ -n "${DATASETS:-}" ]]; then
    read -r -a selected_datasets <<< "$DATASETS"
  else
    selected_datasets=("${all_datasets[@]}")
  fi
  if (( ${#selected_datasets[@]} == 0 )); then echo 'Empty dataset list' >&2; return 2; fi
  for item in "${selected_datasets[@]}"; do
    validate_dataset "$item" || return 2
    if [[ "$seen" == *" $item "* ]]; then echo "Duplicate dataset: $item" >&2; return 2; fi
    seen+="$item "
  done
}
