#!/usr/bin/env bash
# set -euo pipefail

# Command meaning:
# --enable-motor: turn the gripper motor on before motion starts.
# --speed 80: use a fixed clamp motion speed of 80 mm/s.
# --current 0.40: use a fixed clamp current limit / gripping force setting of 0.40 A.
# --interval 2: wait 2 seconds between the close phase and the open phase.
# --open-position 130: treat position 130 mm as the fully open target for this installation.
# --close-position 0: treat position 0 mm as the fully closed target for this installation.
# --grasp-soft: close in small position steps instead of one direct move.
# --grasp-step-mm 5: advance 5 mm per soft-grasp step while approaching the object.
# --contact-current-threshold 0.05: stop the soft close when holding-current feedback reaches 0.05 A.

python3 /home/msc/Desktop/FANUC85_Control/control_gripper/test-gripper-controller.py \
  --no-sudo \
  --enable-motor \
  --speed 80 \
  --current 0.40 \
  --interval 2 \
  --open-position 130 \
  --close-position 0 \
  --grasp-soft \
  --grasp-step-mm 5 \
  --contact-current-threshold 0.05
