#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_ROOT="${TRAIN_ROOT:-./anonymous_data/molli_train}"
VAL_ROOT="${VAL_ROOT:-./anonymous_data/molli_val}"

cd "$PROJECT_DIR"
mkdir -p ./results

python train.py --config-path conf/molli_train data.train_path="$TRAIN_ROOT" data.val_path="$VAL_ROOT"
