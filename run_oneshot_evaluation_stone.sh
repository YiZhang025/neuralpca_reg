#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-./anonymous_data/oneshot_stone}"
MAX_CASES="${MAX_CASES:-3}"

cd "$PROJECT_DIR"
mkdir -p ./results

file_count=$(ls "$DATA_ROOT"/data/* 2>/dev/null | wc -l)
if [ "$file_count" -eq 0 ]; then
  echo "No data found under: $DATA_ROOT/data"
  echo "Please set DATA_ROOT to your anonymized dataset root."
  exit 1
fi

if [ "$file_count" -lt "$MAX_CASES" ]; then
  MAX_CASES="$file_count"
fi

echo "Running oneshot_stone for $MAX_CASES cases"

for ((i=0; i<MAX_CASES; i++)); do
  echo "[Case $i] PCA"
  python evaluate_oneshot_finetune_nmi.py --config-path conf/oneshot_evaluation_stone loss=pca data.train_path="$DATA_ROOT" data.val_path="$DATA_ROOT" data.data_index=$i network.load_checkpoint=null run_dir='oneshot_stone_pca'

  echo "[Case $i] NMI"
  python evaluate_oneshot_finetune_nmi.py --config-path conf/oneshot_evaluation_stone loss=nmi data.train_path="$DATA_ROOT" data.val_path="$DATA_ROOT" data.data_index=$i network.load_checkpoint=null run_dir='oneshot_stone_nmi'

  echo "[Case $i] NMI baseline1"
  python evaluate_oneshot_finetune_nmi.py --config-path conf/oneshot_evaluation_stone loss=nmi network=vm_base1 data.train_path="$DATA_ROOT" data.val_path="$DATA_ROOT" data.data_index=$i network.load_checkpoint=null run_dir='oneshot_stone_nmi_baseline1'
done
