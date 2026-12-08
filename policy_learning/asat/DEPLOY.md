# Deploying the haptic_with_shade baselines on the FANUC (branch `ASAT`)

Policies (`<rep>`), all trained on `batch_20261106-153546` (lampshade on, haptic demos) with the deployed RoboPolicy
setup (10 Hz, 16-step chunks, absolute pose + quaternion + gripper, 2 cameras + state20 LSTM + force window 64), seed 0:
`fm_raw` (RoboPolicy's flow matching = the baseline), `asat_fm` (same flow model on ASAT control points), and the
discrete AR policies `asat`, `acodec2`, `bin`, `beast`, `fast`, `oat` (FAST / ActionCodec2 decode under their grammar).
The robot client (`robot_control/deploy/policy_client.py`) is unchanged; only the policy server differs.

Everything the baselines need is in this branch: code (`policy_learning/asat/`), representation files
(`asat/artifacts/haptic_with_shade/`), the official FAST processor (`asat/vendor/fast`) and ActionCodec2 source
(`asat/vendor/actioncodec2`), the OAT decoder (TorchScript, needs only torch). Checkpoints: Hugging Face
`DiscreteRTC/dRTC`, folder `fanuc/checkpoints/haptic_with_shade/` (public; GitHub draft release as a backup, `--gh`).

## One-time setup on the robot PC

    git fetch origin && git switch ASAT
    cd policy_learning
    bash asat/setup_deploy.sh            # builds asat/.venv-ac2 (ActionCodec2, Python 3.12 via uv) + checks the env
    bash asat/fetch_checkpoints.sh       # all reps from HF DiscreteRTC/dRTC fanuc/ -> asat/checkpoints/haptic_with_shade/

`setup_deploy.sh` checks RoboPolicy's env with `python` on PATH (activate the `robopolicy` env, or set ROBO_PY).

## Run

Terminal 1 (policy server; GPU index as on that machine):

    cd policy_learning && conda activate robopolicy
    bash asat/serve.sh <rep> 9555 0

Terminal 2 (robot client; the server prints this command with the right CONFIG):

    cd robot_control
    POLICY_SERVER_MODE=external POLICY_PORT=9555 \
    CONFIG=../policy_learning/asat/checkpoints/haptic_with_shade/<rep>_seed0.json \
    POLICY_RECORD_ROOT=<dir>/<rep>_seed0/deploy_recordings \
    ./run-policy-client.sh --anchor <FANUC85_Control>/dataset/batch_20261106-153546/anchor.json \
        --action-mode absolute --rotation-encoding quat --control-hz 10 --exec-steps 8 \
        --initial-gripper-state <open|closed>  [--picture-anchor ...]

The server can also run on another GPU machine: same `serve.sh`, then `ssh -N -L 9555:127.0.0.1:9555 <that machine>`
on the robot PC before starting the client. Without POLICY_SERVER_MODE, run-policy-client.sh behaves as before
(starts RoboPolicy's own server); `POLICY_SERVER_SCRIPT=asat/policy_server.py` makes it start ours instead.

## Asynchronous execution with RTC

Add to the client command: `--pipeline --rtc --rtc-delay-steps <D> --replan-steps 2` (drop `--exec-steps`).
The robot keeps moving while the next chunk is inferred; with `--rtc` each request names the executing chunk, the step
being executed and D, and the server (asat/policy_server.py) returns a continuation of it (asat/rtc.py):
asat AR = subdivision of the executing spline, its first ceil(D/2)+3 control-point tokens forced (exact when the hand-off
step is even); asat_fm = the same rows as a Pi-GDM target with a hard 0/1 mask; fm_raw = RTC (Black et al. 2025, Pi-GDM,
soft-masked weights, beta 5); bin AR = committed steps' tokens forced; beast AR = its shifted control rows; fast /
acodec2 / oat cannot continue a chunk (naive async). Set D >= inference latency x control rate (10 Hz): D = 1 for the
flow models, D = 3 for AR; the client prints `[rtc] ...` when an inference took longer than D steps.
`--pipeline` without `--rtc` is the original naive async. Offline check: `python asat/rtc_selftest.py`.

## Notes

- Inference latency (RTX PRO 6000, batch 1, after warm-up): flow models ~33 ms (Pi-GDM RTC ~2x); AR 80-250 ms with
  the KV cache (tokens identical to uncached decoding). Without `--pipeline` execution is synchronous like the
  original deployment (the robot waits during inference).
- A token stream that does not decode is never executed: the server sends a "hold the current pose" chunk
  (gripper 0.5 = keep) and logs `[asat-runtime] WARNING`.
- `bash asat/serve.sh` + `python asat/deploy_selftest.py asat/checkpoints/haptic_with_shade/*_ckpt_final.pt` checks
  every checkpoint offline (synthetic observations, latency).
- Maintainers (training machine): `asat/release_checkpoints.py` writes the checkpoint files (runs/asat_release/),
  uploaded to HF `DiscreteRTC/dRTC` under `fanuc/checkpoints/haptic_with_shade/` (and the draft GitHub release).
