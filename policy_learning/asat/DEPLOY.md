# Deploying the haptic_with_shade baselines on the FANUC

All policies were trained on `batch_20261106-153546` (lampshade on, haptic demonstrations), 10 Hz, 16-step chunks, absolute
pose + quaternion + gripper actions, same inputs as the deployed RoboPolicy model (2 cameras, state20 LSTM, force window 64).
Policies (`<rep>`): `fm_raw` (RoboPolicy's flow matching, the baseline), `asat_fm` (same flow model on ASAT control points),
`asat`, `acodec2`, `bin`, `beast`, `fast`, `oat` (discrete AR; FAST / ActionCodec2 decode under their grammar).
The robot client (`robot_control/deploy/policy_client.py`) is unchanged; only the policy server differs.

## A. Server on the GPU machine (all reps; recommended)

GPU machine:

    cd haptic-policy-learning/policy_learning
    BSPLINE_REPO=/scratch/wangpc/BSplineEncoder bash asat/serve.sh <rep> 9555 0      # rep, port, GPU

Robot PC (tunnel + client; the client only needs the resolved config for the history lengths):

    ssh -N -L 9555:127.0.0.1:9555 <user>@<gpu-machine> &
    POLICY_SERVER_MODE=external POLICY_PORT=9555 CONFIG=<rep>_seed0.json \
    POLICY_RECORD_ROOT=~/asat_deploy/<rep>_seed0/deploy_recordings \
    ./run-policy-client.sh --anchor <FANUC85_Control>/dataset/batch_20261106-153546/anchor.json \
        --action-mode absolute --rotation-encoding quat --control-hz 10 --exec-steps 8 \
        --initial-gripper-state <open|closed>  [--picture-anchor ...]

`<rep>_seed0.json` = `runs/asat_policies/haptic_with_shade/<rep>/seed0/run_config.resolved.json` (also in the bundle below).

## B. Server on the robot PC (fm_raw, asat_fm, asat, bin, beast)

GPU machine: `PYTHONPATH=src python asat/make_deploy_bundle.py <rep>` -> `runs/asat_deploy/<rep>_seed0/`; copy that folder
and this branch's `policy_learning/asat/` to the robot PC (its RoboPolicy checkout = ROBO_ROOT). Then on the robot PC:

    ROBO_ROOT=<robopolicy checkout with asat/> \
    POLICY_SERVER_SCRIPT=<ROBO_ROOT>/asat/policy_server.py \
    CHECKPOINT=<bundle>/<rep>_seed0_ckpt_final.pt CONFIG=<bundle>/<rep>_seed0.json \
    ./run-policy-client.sh --anchor ... --action-mode absolute --rotation-encoding quat --control-hz 10 --exec-steps 8 \
        --initial-gripper-state <open|closed>

(fast / oat / acodec2 need extra code and envs on the server side: use A.)

## Notes

- Inference latency (RTX PRO 6000, batch 1): FM 33 ms; AR 105-300 ms (no KV cache yet). Execution is synchronous like the
  original deployment: the robot waits during inference.
- If a token stream ever fails to decode, the server sends a "hold the current pose" chunk (gripper 0.5 = keep) and logs
  `[asat-runtime] WARNING`; nothing out of range is executed.
- RTC / asynchronous execution for ASAT is not wired yet (the client's `--pipeline` is naive async).
