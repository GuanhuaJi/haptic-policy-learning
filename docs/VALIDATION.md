# Static validation

## Passed
- Python syntax: 182 files.
- Bash syntax: 37 scripts.
- JSON parsing: 507 files.
- High-confidence token/private-key pattern matches: 0 (not a complete security audit).

## Findings
- policy_learning/src/policies/config/l4_single_stage_longer.json: Expecting property name enclosed in double quotes: line 40 column 5 (char 862)

## Modified imported files
- `robot_control/run-camera-recorder-server.sh`
- `robot_control/run-convert-last-batch-to-robopolicy.sh`
- `robot_control/run-keyboard-teleop.sh`
- `robot_control/run-minimal-camera-test.sh`
- `robot_control/run-policy-client.sh`
- `robot_control/run-replay-episode.sh`
- `robot_control/run-robot-controller.sh`
- `robot_control/run-stream-cameras.sh`
- `policy_learning/run-fanuc-haptic-training.sh`

## Not tested
Windows C/C++ builds, vendor SDK integration, Python dependency installation, GPU training, cameras, robot connections, and physical rollout were not tested on this Mac. No hardware-control commands were run.

## Unified entrypoint checks

Mocked-command checks passed for conversion argument forwarding, preservation of paths containing spaces, no implicit overwrite, validation of the selected output directory, training working directory/PYTHONPATH, rejection of conflicting output flags, and deployment's required-checkpoint/configuration guard. These checks do not import learning dependencies or operate hardware.

The JSON parsing failure above is inherited from upstream: `l4_single_stage_longer.json` contains `//` comments and is a historical non-FANUC configuration. It is retained unchanged for provenance and is not used by the root workflow. Do not use it as strict JSON without removing its comments.
