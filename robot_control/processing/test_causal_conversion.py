"""Regression tests for causal command observations and final-grid alignment."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from processing import convert_fanuc_batch_to_robopolicy as converter


class CausalConversionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.batch = Path(self.tmp.name)
        self.ep = self.batch / "episode_000001"
        self.ep.mkdir()
        (self.batch / "anchor.json").write_text(json.dumps({"yaw_deg": 10}))
        self.rows = []
        for i in range(7):
            row = dict(
                t_perf_ns=1_000_000_000 + i * 100_000_000,
                cmd_sent=int(i > 0), curr_x_m=0.001 * i, curr_y_m=0, curr_z_m=0,
                target_x_m=0.001 * i + 0.0005, target_y_m=0, target_z_m=0,
                target_yaw_deg=10 * (i + 1), win_grip_open=0, win_grip_close=int(i == 2),
            )
            row.update({col: i for col in converter.DEFAULT_FORCE_COLUMNS})
            self.rows.append(row)
        self.write_csv("robot_control.csv", self.rows)
        self.cameras()

    def write_csv(self, name, rows):
        with (self.ep / name).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def cameras(self, first=0):
        for cam in converter.CAMERAS:
            self.write_csv(f"{cam}_frames.csv", [
                dict(t_capture_perf_ns=row["t_perf_ns"], frame_index=i)
                for i, row in enumerate(self.rows) if i >= first
            ])

    def convert(self, **overrides):
        options = dict(
            hz=10, include_idle=False, distance_threshold_m=None,
            rotation_threshold_deg=None, downsample_stride=1, time_base="grid",
            master_camera="external", state_match="latest", video_match="latest",
            action_mode="absolute", force_window=3,
        )
        options.update(overrides)
        return converter.make_episode_arrays(self.ep, **options)

    def yaw(self, quat):
        return np.rad2deg(2 * np.arctan2(quat[:, 2], quat[:, 3]))

    def test_inputs_are_previous_commands_and_labels_stay_current(self):
        result = self.convert()
        np.testing.assert_allclose(self.yaw(result.eef_quat), [10, 20, 30, 40, 50, 60], atol=1e-5)
        np.testing.assert_allclose(self.yaw(result.actions[:, 3:7]), [20, 30, 40, 50, 60, 70], atol=1e-5)
        np.testing.assert_array_equal(result.gripper_qpos[:, 0], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(result.actions[:, 7], [0, 1, 1, 1, 1, 1])
        np.testing.assert_allclose(result.eef_pos[:, 0], np.arange(1, 7) * .001)
        np.testing.assert_array_equal(result.force_window[:, -1, 0], np.arange(1, 7))

    def test_stride_uses_previous_final_sample_and_preserves_modalities(self):
        result = self.convert(downsample_stride=2)
        np.testing.assert_allclose(self.yaw(result.eef_quat), [10, 20, 40], atol=1e-5)
        np.testing.assert_allclose(self.yaw(result.actions[:, 3:7]), [20, 40, 60], atol=1e-5)
        np.testing.assert_array_equal(result.gripper_qpos[:, 0], [0, 0, 1])
        np.testing.assert_array_equal(result.frame_indices["external"], [1, 3, 5])
        np.testing.assert_array_equal(result.force_window[:, -1, 0], [1, 3, 5])
        np.testing.assert_allclose(result.eef_pos[:, 0], [.001, .003, .005])

    def test_delta_yaw_is_relative_to_the_same_previous_final_command(self):
        result = self.convert(downsample_stride=2, action_mode="delta")
        np.testing.assert_allclose(self.yaw(result.eef_quat), [10, 20, 40], atol=1e-5)
        np.testing.assert_allclose(self.yaw(result.actions[:, 3:7]), [10, 20, 20], atol=1e-5)
        np.testing.assert_allclose(result.actions[:, 0], .0005, atol=1e-8)

    def test_filtering_precedes_history_shift(self):
        result = self.convert(rotation_threshold_deg=20)
        np.testing.assert_allclose(self.yaw(result.eef_quat)[1:], self.yaw(result.actions[:-1, 3:7]), atol=1e-5)
        np.testing.assert_array_equal(result.gripper_qpos[1:, 0], result.actions[:-1, 7])

    def test_first_state_uses_prior_sent_command_if_recorded(self):
        self.cameras(first=2)
        result = self.convert(initial_yaw_deg=-50)
        self.assertAlmostEqual(float(self.yaw(result.eef_quat)[0]), 20, places=4)
        self.assertEqual(result.gripper_qpos[0, 0], 0)
        self.assertEqual(result.actions[0, 7], 1)

    def test_missing_initial_yaw_fails_instead_of_copying_label(self):
        (self.batch / "anchor.json").unlink()
        with self.assertRaisesRegex(ValueError, "initial-yaw-deg"):
            self.convert()
        result = self.convert(initial_yaw_deg=-5)
        self.assertAlmostEqual(float(self.yaw(result.eef_quat)[0]), -5, places=4)

    def test_legacy_absolute_mode_and_constant_yaw(self):
        old = self.convert(state_command_mode="legacy")
        np.testing.assert_array_equal(old.eef_quat, old.actions[:, 3:7])
        np.testing.assert_array_equal(old.gripper_qpos[:, 0], old.actions[:, 7])
        fixed = self.convert(force_constant_yaw=15)
        np.testing.assert_allclose(self.yaw(fixed.eef_quat), 15, atol=1e-5)
        np.testing.assert_allclose(self.yaw(fixed.actions[:, 3:7]), 15, atol=1e-5)

    def test_scalar_yaw_uses_identical_causal_convention(self):
        result = self.convert(rotation_encoding="yaw")
        np.testing.assert_array_equal(result.eef_quat[:, 0], [10, 20, 30, 40, 50, 60])
        np.testing.assert_array_equal(result.actions[:, 3], [20, 30, 40, 50, 60, 70])


if __name__ == "__main__":
    unittest.main()
