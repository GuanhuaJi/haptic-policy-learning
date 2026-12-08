#!/usr/bin/env bash
# Serve one trained haptic_with_shade baseline on THIS (GPU) machine for the FANUC client (external-server mode).
#
#   BSPLINE_REPO=/path/to/BSplineEncoder bash asat/serve.sh <rep> [port=9555] [gpu=0] [seed=0]
#
# rep: fm_raw | asat_fm | asat | acodec2 | bin | beast | fast | oat. Listens on 127.0.0.1:<port> only; reach it from the
# robot PC with an SSH tunnel and run robot_control/run-policy-client.sh with POLICY_SERVER_MODE=external (printed below).
set -euo pipefail
REP=${1:?rep}; PORT=${2:-9555}; GPU=${3:-0}; SEED=${4:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PL=$(dirname "$HERE")
: "${BSPLINE_REPO:?set BSPLINE_REPO}"
RUN=$PL/runs/asat_policies/haptic_with_shade/$REP/seed$SEED
CKPT=$RUN/checkpoints/ckpt_final.pt
[ -f "$CKPT" ] || { echo "missing $CKPT" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="$PL/src" HF_HOME=${HF_HOME:-/scratch/wangpc/.cache/huggingface}
export FAST_DIR=$BSPLINE_REPO/third_party/ref_code/fast OAT_DIR=$BSPLINE_REPO/third_party/ref_code/oat
export AC2_PY=$BSPLINE_REPO/third_party/envs/conda/exp-ac2/bin/python AC2_PYTHONPATH="$BSPLINE_REPO/EXP:$BSPLINE_REPO/src"
cat <<EOF
[asat/serve.sh] rep=$REP seed=$SEED gpu=$GPU port=$PORT
  checkpoint: $CKPT
On the robot PC:
  ssh -N -L $PORT:127.0.0.1:$PORT $(whoami)@$(hostname -f) &        # tunnel (keep it open)
  cd <FANUC85_Control or haptic-policy-learning/robot_control>
  POLICY_SERVER_MODE=external POLICY_PORT=$PORT CONFIG=<copy of $RUN/run_config.resolved.json> \\
  POLICY_RECORD_ROOT=<dir>/${REP}_seed${SEED}/deploy_recordings \\
  ./run-policy-client.sh --anchor <dataset/batch_20261106-153546/anchor.json> \\
      --action-mode absolute --rotation-encoding quat --control-hz 10 --exec-steps 8 --initial-gripper-state <open|closed>
EOF
cd "$PL"
exec "$PL/.venv/bin/python" -u asat/policy_server.py --checkpoint "$CKPT" --config "$RUN/run_config.resolved.json" \
  --host 127.0.0.1 --port "$PORT"
