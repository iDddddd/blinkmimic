#!/bin/bash
# Existing world-model recipe, single forward reference, frozen teacher physics/reward.
# Overrides go last, e.g. --iterations 100 for a short run.
set -euo pipefail
cd "$(dirname "$0")/.."
TASK_DIR=${1:-logs/f1_forward_nominal}
if (( $# > 0 )); then shift; fi
exec bash scripts/train.sh "$TASK_DIR" \
  --robot f1_forward_nominal --motion_dir data/motions/seed_f1_npz \
  --num_envs 1024 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --contact_reward 0 --ankle_chair_weight 0 --seat_slide_weight 0 \
  --motor_torque_weight 0 --foot_landing_weight 0 "$@"
