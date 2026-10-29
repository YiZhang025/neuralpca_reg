#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-./anonymous_data/oneshot_stone}"
MAX_CASES="${MAX_CASES:-3}"
METHODS="${METHODS:-pca nmi nmi_baseline1}"
DATA_ROOT="$("$PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$DATA_ROOT")"
cd "$PROJECT_DIR"
"$PYTHON" scripts/check_data.py "$DATA_ROOT"
file_count=$("$PYTHON" -c 'import pathlib,sys; print(sum(p.is_file() and (p.name.endswith(".npy") or p.name.endswith(".nii.gz")) for p in (pathlib.Path(sys.argv[1])/"data").iterdir()))' "$DATA_ROOT")
if ! [[ "$MAX_CASES" =~ ^[1-9][0-9]*$ ]]; then echo "MAX_CASES must be a positive integer" >&2; exit 2; fi
if (( file_count < MAX_CASES )); then MAX_CASES="$file_count"; fi
read -r -a selected_methods <<< "$METHODS"
if (( ${#selected_methods[@]} == 0 )); then echo "METHODS must select at least one method" >&2; exit 2; fi
for method in "${selected_methods[@]}"; do
  case "$method" in pca|nmi|nmi_baseline1) ;; *) echo "Unknown method: $method" >&2; exit 2;; esac
done
for ((i=0; i<MAX_CASES; i++)); do
  for method in "${selected_methods[@]}"; do
    loss="$method"; network=vm
    if [[ "$method" == nmi_baseline1 ]]; then loss=nmi; network=vm_base1; fi
    "$PYTHON" evaluate_oneshot_finetune_nmi.py --config-path conf/oneshot_evaluation_stone loss="$loss" network="$network" data.train_path="$DATA_ROOT" data.val_path="$DATA_ROOT" data.data_index="$i" network.load_checkpoint=null run_dir="oneshot_stone_$method" "$@"
  done
done
