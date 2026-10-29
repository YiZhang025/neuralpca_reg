#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
TRAIN_ROOT="${TRAIN_ROOT:-./anonymous_data/molli_train}"
VAL_ROOT="${VAL_ROOT:-./anonymous_data/molli_val}"
TRAIN_ROOT="$("$PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$TRAIN_ROOT")"
VAL_ROOT="$("$PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$VAL_ROOT")"
cd "$PROJECT_DIR"
"$PYTHON" scripts/check_data.py "$TRAIN_ROOT"
"$PYTHON" scripts/check_data.py "$VAL_ROOT"
"$PYTHON" train.py --config-path conf/molli_train loss=pca data.train_path="$TRAIN_ROOT" data.val_path="$VAL_ROOT" "$@"
