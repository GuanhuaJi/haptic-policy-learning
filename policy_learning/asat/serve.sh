#!/usr/bin/env bash
# Serve one haptic_with_shade baseline for the FANUC client (robot_control/run-policy-client.sh, external-server mode).
#
#   bash asat/serve.sh <rep> [port=9555] [gpu=0] [seed=0]
#
# rep: fm_raw | asat_fm | asat | acodec2 | bin | beast | fast | oat.  Checkpoint: asat/checkpoints/haptic_with_shade/
# <rep>_seed<seed>_ckpt_final.pt (asat/fetch_checkpoints.sh), else this machine's training run. Python: $ROBO_PY, else
# policy_learning/.venv, else `python` (e.g. the activated robopolicy conda env). Listens on 127.0.0.1:<port>.
# Run it on the robot PC itself, or on a GPU machine and tunnel the port (ssh -N -L <port>:127.0.0.1:<port> ...).
set -euo pipefail
REP=${1:?rep}; PORT=${2:-9555}; GPU=${3:-0}; SEED=${4:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PL=$(dirname "$HERE")
REL=$HERE/checkpoints/haptic_with_shade/${REP}_seed$SEED
RUN=$PL/runs/asat_policies/haptic_with_shade/$REP/seed$SEED
if [ -f "${REL}_ckpt_final.pt" ]; then CKPT=${REL}_ckpt_final.pt; CFG=$REL.json
elif [ -f "$RUN/checkpoints/ckpt_final.pt" ]; then CKPT=$RUN/checkpoints/ckpt_final.pt; CFG=$RUN/run_config.resolved.json
else echo "no checkpoint for $REP seed $SEED: run asat/fetch_checkpoints.sh $REP" >&2; exit 2; fi
PY=${ROBO_PY:-}
[ -n "$PY" ] || { [ -x "$PL/.venv/bin/python" ] && PY=$PL/.venv/bin/python; } || PY=python
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="$PL/src${PYTHONPATH:+:$PYTHONPATH}"
cat <<EOF
[asat/serve.sh] rep=$REP seed=$SEED gpu=$GPU port=$PORT python=$PY
  checkpoint: $CKPT
  config:     $CFG
Client (robot PC; tunnel the port first if this is another machine):
  POLICY_SERVER_MODE=external POLICY_PORT=$PORT CONFIG=$CFG \\
  POLICY_RECORD_ROOT=<dir>/${REP}_seed${SEED}/deploy_recordings \\
  ./run-policy-client.sh --anchor <FANUC85_Control>/dataset/batch_20261106-153546/anchor.json \\
      --action-mode absolute --rotation-encoding quat --control-hz 10 --exec-steps 8 --initial-gripper-state <open|closed>
EOF
cd "$PL"
exec "$PY" -u asat/policy_server.py --checkpoint "$CKPT" --config "$CFG" --host 127.0.0.1 --port "$PORT"
