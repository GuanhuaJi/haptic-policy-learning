"""Offline deployment regression tests; no camera, UDP or gripper hardware."""

import argparse
import math
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deploy import policy_client as client


def robot():
    return client.RobotState(
        x=0.5, y=0.02, z=-0.05, vx=0, vy=0, vz=0,
        fx=0, fy=0, fz=0, tx=0, ty=0, tz=0,
        corrected_fx=0, corrected_fy=0, corrected_fz=0,
        yaw_deg=0, received_perf=0,
    )


def args(**overrides):
    values = dict(
        n_obs_steps=20, n_image_obs_steps=2, history_padding="current",
        control_hz=10, stream_hz=0, yaw_deg=0, lock_yaw=None,
        max_step_m=0.12, gripper=None, action_mode="absolute", exec_steps=1,
        fresh_frame_timeout_s=2, force_limit_n=50,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def action(yaw=0, grip=None):
    pose = np.r_[np.array([0.5, 0.02, -0.05]), client.yaw_to_rot(yaw)].astype(np.float32)
    return pose if grip is None else np.r_[pose, np.float32(grip)]


class PolicyClientTests(unittest.TestCase):
    def setUp(self):
        self.rotation = patch.object(client, "ROTATION_ENCODING", "quat")
        self.rotation.start()
        self.addCleanup(self.rotation.stop)

    def test_quaternion_decode_is_scale_invariant(self):
        for yaw in (-67.3, 0, 15.8, 90, 120):
            for scale in (0.8, 1.0, 1.1, -1.0):
                with self.subTest(yaw=yaw, scale=scale):
                    self.assertAlmostEqual(client.quat_to_yaw_deg(client.yaw_to_quat(yaw) * scale), yaw, places=4)

    def test_degenerate_quaternion_rejected_before_execution(self):
        for quat in ([0, 0, 0, 0], [0, 0, 0, 1e-9], [0, 0, 0, math.nan]):
            candidate = action(grip=1)
            candidate[3:7] = quat
            self.assertFalse(client.validate_chunk(candidate[None], robot(), args())[0])
        self.assertFalse(client.validate_chunk(np.zeros((2, 6)), robot(), args())[0])

    def test_padding_matches_training_startup_indices(self):
        for current in range(25):
            history = deque(range(current + 1), maxlen=20)
            expected = [current if i < 0 else i for i in range(current - 19, current + 1)]
            self.assertEqual(client.padded_observation_history(history, 20), expected)
            self.assertEqual(list(history), list(range(max(0, current - 19), current + 1)))
        self.assertEqual(client.padded_observation_history([0, 1], 4, "first"), [0, 0, 0, 1])
        self.assertEqual(client.padded_observation_history([0, 1], 2), [0, 1])

    def test_checkpoint_info_sets_history_and_preserves_legacy_gripper_zeros(self):
        settings = args(n_obs_steps=1, n_image_obs_steps=1)
        gripper = client.GripperKeyController("closed")
        info = dict(ok=True, action_dim=8, n_obs_steps=20, n_image_obs_steps=2)
        client.configure_policy_client(settings, info, gripper)
        self.assertEqual((settings.n_obs_steps, settings.n_image_obs_steps), (20, 2))
        self.assertEqual(client.make_policy_state(robot(), settings.gripper)[7], 1)
        client.configure_policy_client(settings, {**info, "action_dim": 7}, gripper)
        np.testing.assert_array_equal(client.make_policy_state(robot(), settings.gripper)[7:], [0, 0])
        with self.assertRaises(ValueError):
            client.configure_policy_client(settings, {**info, "action_dim": 5}, gripper)

    def test_unknown_initial_gripper_state_requires_initialization(self):
        gripper = client.GripperKeyController()
        self.assertIsNotNone(client.gripper_rollout_error(args(gripper=gripper)))
        with self.assertRaises(ValueError):
            client.make_policy_state(robot(), gripper)
        with patch.object(client.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
            gripper._run("close", ["fake-command"])
        self.assertIsNone(client.gripper_rollout_error(args(gripper=gripper)))
        self.assertEqual(client.make_policy_state(robot(), gripper)[7], 1)

    def test_auto_padding_uses_new_checkpoint_or_legacy_server_fallback(self):
        info = dict(ok=True, action_dim=8, n_obs_steps=20, n_image_obs_steps=2)
        gripper = client.GripperKeyController("closed")
        settings = args(history_padding="auto")
        client.configure_policy_client(settings, {**info, "history_padding": "first"}, gripper)
        self.assertEqual(settings.history_padding, "first")
        legacy_settings = args(history_padding="auto")
        client.configure_policy_client(legacy_settings, info, gripper)
        self.assertEqual(legacy_settings.history_padding, "current")

    def test_gripper_hysteresis_busy_success_failure_and_manual_recovery(self):
        gripper = client.GripperKeyController("open")
        with patch.object(client.threading, "Thread") as thread:
            self.assertFalse(gripper.trigger_policy(0.1))
            self.assertFalse(gripper.trigger_policy(0.5))
            thread.assert_not_called()
            self.assertTrue(gripper.trigger_policy(0.9))
            self.assertEqual(gripper.state, 0)  # no optimistic state update
            self.assertFalse(gripper.trigger_policy(0.9))  # still busy
            self.assertEqual(thread.call_count, 1)
        with patch.object(client.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
            gripper._run("close", ["fake-command"])
        self.assertEqual(gripper.state, 1)
        self.assertFalse(gripper.trigger_policy(0.9))  # suppress repeats
        self.assertFalse(gripper.trigger_policy(0.5))
        with patch.object(client.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="failed")):
            gripper._run("open", ["fake-command"])
        self.assertEqual(gripper.state, 1)  # last successful command retained
        self.assertIsNotNone(client.gripper_rollout_error(args(gripper=gripper)))
        with patch.object(client.threading, "Thread"):
            self.assertFalse(gripper.trigger_policy(0))
            self.assertTrue(gripper.trigger("open"))  # explicit recovery
        with patch.object(client.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
            gripper._run("open", ["fake-command"])
        self.assertEqual(gripper.state, 0)
        self.assertIsNone(client.gripper_rollout_error(args(gripper=gripper)))

    def test_delta_conversion_retains_gripper_action(self):
        delta = np.r_[0.001, 0.002, 0.003, client.yaw_to_quat(10), 1].astype(np.float32)
        result = client.actions_to_absolute(delta[None], robot(), "delta")[0]
        self.assertEqual(result.shape, (8,))
        self.assertEqual(result[-1], 1)
        np.testing.assert_allclose(result[:3], [0.501, 0.022, -0.047])
        self.assertAlmostEqual(client.quat_to_yaw_deg(result[3:7]), 10, places=4)

    def test_streaming_accepts_pose_only_start_and_dispatches_gripper_once(self):
        for encoding in ("quat", "yaw"):
            with self.subTest(encoding=encoding), patch.object(client, "ROTATION_ENCODING", encoding):
                gripper = Mock()
                settings = args(stream_hz=20, gripper=gripper)
                prev = action(0)
                target = action(120, grip=1)
                with patch.object(client, "latest_robot_state", return_value=robot()), \
                     patch.object(client, "sleep_with_optional_preview", return_value=None), \
                     patch.object(client, "send_action", side_effect=lambda s, c, r, a, **kw: client.rot_to_yaw_deg(a[3:])) as send:
                    _, yaw, key = client.send_waypoint(
                        send_sock=Mock(), recv_sock=Mock(), controller=Mock(), robot=robot(),
                        prev_target=prev, action=target, args=settings, force_buf=None,
                        wire_compensator=None, preview_recorder=None, preview_status="", counts_text="",
                    )
                gripper.trigger_policy.assert_called_once_with(1)
                self.assertEqual(send.call_count, 2)
                midpoint = send.call_args_list[0].args[3]
                self.assertAlmostEqual(client.rot_to_yaw_deg(midpoint[3:]), 60, places=4)
                self.assertAlmostEqual(yaw, 120, places=4)
                self.assertIsNone(key)

    def test_pose_only_anchor_move_does_not_command_gripper(self):
        gripper = Mock()
        with patch.object(client, "sleep_with_optional_preview", return_value=None), \
             patch.object(client, "send_action", return_value=0):
            client.send_waypoint(
                send_sock=Mock(), recv_sock=Mock(), controller=Mock(), robot=robot(),
                prev_target=None, action=action(), args=args(gripper=gripper), force_buf=None,
                wire_compensator=None, preview_recorder=None, preview_status="", counts_text="",
            )
        gripper.trigger_policy.assert_not_called()

    def test_invalid_chunk_never_sends_robot_or_gripper_command(self):
        self.run_chunk(invalid=True)

    def test_pipeline_validates_rotations_and_preserves_gripper_action(self):
        class ImmediateWorker:
            def __init__(self, target, args, **kwargs):
                self.target, self.args = target, args

            def start(self):
                self.target(*self.args)

            def is_alive(self):
                return False

        for invalid in (False, True):
            with self.subTest(invalid=invalid):
                gripper = client.GripperKeyController("closed")
                settings = args(gripper=gripper, replan_steps=2)
                candidate = action(15, grip=0)
                if invalid:
                    candidate[3:7] = 0
                recorder = Mock()
                image = np.zeros((2, 2, 3), dtype=np.uint8)
                recorder.latest_images.return_value = (image, image)
                with patch.object(client.threading, "Thread", ImmediateWorker), \
                     patch.object(client, "latest_robot_state", return_value=robot()), \
                     patch.object(client, "send_msg") as request, \
                     patch.object(client, "recv_msg", return_value=dict(ok=True, actions=candidate[None])), \
                     patch.object(client, "sleep_with_optional_preview", return_value=None), \
                     patch.object(client, "send_waypoint", return_value=(robot(), 15, ord("q"))) as waypoint:
                    _, status = client.run_pipelined_rollout(
                        policy=Mock(), recorder=recorder, recv_sock=Mock(), send_sock=Mock(),
                        controller=Mock(), robot=robot(), args=settings, robot_logger=Mock(),
                        force_buf=deque([np.zeros(6)], maxlen=64), obs_buf=deque(maxlen=20),
                        wire_compensator=None,
                    )
                self.assertEqual(len(request.call_args.args[1]["state_seq"]), 20)
                if invalid:
                    self.assertTrue(status.startswith("REJECTED:"))
                    waypoint.assert_not_called()
                else:
                    self.assertEqual(status, "QUIT REQUESTED")
                    self.assertEqual(waypoint.call_args.kwargs["action"].shape, (8,))
                    self.assertEqual(waypoint.call_args.kwargs["action"][-1], 0)

    def test_absolute_chunk_sends_gripper_state_and_padded_history(self):
        self.run_chunk(invalid=False)

    def run_chunk(self, *, invalid):
        gripper = client.GripperKeyController("closed")
        gripper.trigger_policy = Mock()
        settings = args(gripper=gripper)
        candidate = action(15, grip=0)
        if invalid:
            candidate[3:7] = 0
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        initial = (image, image, client.make_policy_state(robot(), gripper), 0)
        history = deque([initial], maxlen=20)
        send_socket = Mock()
        controller = Mock()
        controller.fanucXYZYawConverter.return_value = [0.0] * 30
        with patch.object(client, "wait_for_fresh_camera_images", return_value=(image, image, (1, 1), "ok")), \
             patch.object(client, "latest_robot_state", return_value=robot()), \
             patch.object(client, "send_msg") as request, \
             patch.object(client, "recv_msg", return_value=dict(ok=True, actions=candidate[None])), \
             patch.object(client, "sleep_with_optional_preview", return_value=None):
            result = client.predict_and_execute_chunk(
                policy=Mock(), recorder=Mock(), recv_sock=Mock(), send_sock=send_socket,
                controller=controller, robot=robot(), args=settings, robot_logger=Mock(),
                force_buf=deque([np.zeros(6)], maxlen=64), last_camera_indices=None, obs_buf=history,
            )
        payload = request.call_args.args[1]
        self.assertEqual(len(payload["state_seq"]), 20)
        self.assertEqual(len(payload["external_bgr_seq"]), 2)
        self.assertTrue(all(state[7] == 1 for state in payload["state_seq"]))
        if invalid:
            self.assertFalse(result[2])
            send_socket.sendto.assert_not_called()
            gripper.trigger_policy.assert_not_called()
        else:
            self.assertTrue(result[2])
            send_socket.sendto.assert_called_once()
            gripper.trigger_policy.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
