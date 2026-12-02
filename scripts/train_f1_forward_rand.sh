#!/bin/bash
# All non-sitting references, explicit PD and waist/ankle linkages.
set -euo pipefail
cd "$(dirname "$0")/.."
TASK_DIR=${1:-logs/f1_forward_rand}
if (( $# > 0 )); then shift; fi
exec bash scripts/train.sh "$TASK_DIR" \
  --robot f1_nosit_rand_linkage --motion_dir data/motions/f1_npz_nosit \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 \
  --contact_reward 0 --ankle_chair_weight 0 --seat_slide_weight 0 \
  --motor_torque_weight 0 --foot_landing_weight 0 "$@"
