# Gripper Support (auto-detected, zero-flag)

2026-09-09 · converter + deploy client + policy server

Newer recordings log the haptic device's momentary grip buttons as two
`robot_control.csv` columns: `win_grip_open`, `win_grip_close`. When these
columns are present the entire pipeline handles the gripper **automatically —
no new CLI flags anywhere**. Recordings without the columns convert and deploy
**bit-for-bit as before**.

## 1. Detection

- **Converter**: gripper mode is ON iff the episode's `robot_control.csv`
  header contains both `win_grip_open` and `win_grip_close`.
  All episodes of one conversion must agree; a mixture of old/new recordings
  raises a clear error ("mixed gripper recording formats … convert them as
  separate datasets").
- **Deploy client**: asks the policy server `{"type": "info"}` at connect and
  enables gripper mode when `action_dim == 3 + rot_dim + 1`; as a fallback
  (older server) it detects the extra dim from the first received action
  vector. Old 7-dim (or 4-dim yaw) checkpoints → gripper code never runs.

## 2. Event → state reconstruction (converter)

The buttons are momentary pulses, not a state. `reconstruct_gripper_state()`
integrates them into a piecewise-constant holding state g(t) ∈ {0, 1}:

- rising edge of `close` → g = 1 (holding); rising edge of `open` → g = 0;
- **initial state is inferred**: first event `open` → episode starts holding
  (object pre-grasped, e.g. lightbulb); first event `close` → starts released;
  no events → holding throughout.

## 3. Dataset layout

- **Actions: one trailing dim appended** — `[x, y, z, rot(4|1), grip]` →
  8-D (quat) / 5-D (yaw). `grip` is the *target holding state* (absolute in
  both `--action-mode absolute` and `delta`). Existing slices
  (`action[:3]`, `action[3:3+rot_dim]`) are unchanged.
- **State: shape unchanged (9-D / 6-D)** — g(t) is written into the existing
  `robot0_gripper_qpos[:, 0]` placeholder (channel 1 stays 0). No state-feature
  config changes needed.
- Metadata: h5 attr / manifest / conversion report carry `has_gripper`;
  the report also prints `action_dim`. The `--config-out` template writes the
  correct actions shape automatically.

## 4. Training

No robopolicy code changes needed: `FeatureConfig` derives `action_dim` from
the config's actions shape; the flow-matching loss covers the new dim. Only
requirement: hand-written configs must set actions `shape` to `[8]` (quat) or
`[5]` (yaw) — copy it from the conversion report / emitted template.
Min-max normalization maps {0,1} cleanly.
To train WITHOUT the gripper on new-format data, set the shape back to [7]/[4]
(the dataloader truncates the trailing dim).

## 5. Deployment (policy_client.py)

- `GripperRuntime` tracks the commanded holding state (init 1 = holding,
  matching the converter's no-event default) and fires the same subprocess the
  teleop side uses (`control_gripper/test-gripper-controller.py`, default
  speed/current/positions), one command at a time in a daemon thread.
- Decode: `grip = action[3 + rot_dim]`, threshold 0.5, a command is sent only
  when the thresholded state **changes** (no re-sending every step).
- Observation: the state vector's gripper slot is filled with the current
  commanded state when gripper mode is on, else 0 (old-checkpoint behavior).
- Policy server additions (robopolicy): runtime exposes `action_dim`; server
  answers `{"type": "info"}` with `{action_dim, n_obs_steps, uses_force}`.
  Old client + new server / new client + old server both degrade gracefully.

## 6. Known startup detail

If the server predates the `info` request, gripper mode activates only when
the first action arrives — the very first inference then sees 0 in the state
gripper slot (training had 1). With `info` support (current server) this
window does not exist.

## 7. Verified (2026-09-09)

- lightbulb (50 eps, real data): converts to 8-D actions, release transition at
  ~73% of the episode, `has_gripper: true`, template shape [8];
- HexkeySearchInsert (old format): 7-D, all-zero gripper slot, byte-compatible;
- mixed-format conversion: raises the explicit error;
- `reconstruct_gripper_state`: 4/4 synthetic cases (open-only / close-first /
  close-then-open / no events);
- client: `action_grip_value` 7-D→None / 8-D→value; `GripperRuntime` state
  machine (activate → release → re-grasp) with stubbed subprocess; gripper
  script path resolves.
