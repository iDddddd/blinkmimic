#!/bin/bash
# Train with the released recipe (scripts/presets.sh, PRESET[main]).
# Usage: bash scripts/train.sh <task_dir> [extra train.py flags, e.g. --seed 1]
# Each invocation (including --resume) writes to task_dir/YYYYmmdd_HHMMSS.
# Default: 6000 iterations. Python: $PYTHON, default "uv run python".
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/presets.sh
TASK_DIR=${1:?usage: bash scripts/train.sh <task_dir> [train.py flags]}; shift
for arg in "$@"; do
  case "$arg" in
    --log_dir|--log_dir=*)
      echo 'Pass the task directory as the first argument, not --log_dir.' >&2
      exit 2
      ;;
  esac
done
mkdir -p "$TASK_DIR"
RUN_TIMESTAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
LOG_DIR="$TASK_DIR/$RUN_TIMESTAMP"
RUN_INDEX=0
# mkdir is atomic: simultaneous launches cannot share a directory.
while ! mkdir "$LOG_DIR" 2>/dev/null; do
  if [[ ! -e "$LOG_DIR" && ! -L "$LOG_DIR" ]]; then
    echo "Cannot create training directory: $LOG_DIR" >&2
    exit 1
  fi
  RUN_INDEX=$((RUN_INDEX + 1))
  LOG_DIR="$TASK_DIR/${RUN_TIMESTAMP}_$RUN_INDEX"
done
echo "Training directory (Asia/Shanghai): $LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # the reference runs used 4 CPU threads
PYTHONPATH=src ${PYTHON:-uv run python} -u -m blinkmimic.train ${PRESET[main]} "$@" --log_dir "$LOG_DIR" 2>&1 \
  | tee "$LOG_DIR/stdout.log"
