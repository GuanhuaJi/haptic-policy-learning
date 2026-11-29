"""Training/deployment temporal alignment and legacy checkpoint compatibility."""

import copy

import numpy as np
import pytest

from policies.config.run_config import RunConfig
from policies.datasets.robot_datasetv2 import _feature_indices
from policies.datasets.schema import FeatureDef
from policies.training.policy_loading import _checkpoint_run_config
from scripts.policies.fanuc_policy_runtime import FanucPolicyRuntime


def run_config():
    return {
        "feature": {"features": [
            dict(key="actions", shape=[8], paths=["actions"], future=15),
            dict(key="state", shape=[9], paths=["state"], history=19),
        ]},
        "dataset": {"data_dir": "/unused"},
    }


def test_new_training_defaults_to_first_frame_and_serializes_padding():
    cfg = RunConfig.model_validate(run_config())
    assert cfg.feature.history_padding == "first"
    assert cfg.to_json_dict()["feature"]["history_padding"] == "first"


@pytest.mark.parametrize("mode", ["first", "current"])
def test_training_runtime_histories_agree_at_every_startup_step(mode):
    state = FeatureDef(key="state", shape=(9,), history=19)
    runtime = FanucPolicyRuntime.__new__(FanucPolicyRuntime)
    runtime.history_padding = mode
    for current in range(30):
        actual = _feature_indices(current, state, mode)
        deployed = runtime._stack_history(list(range(current + 1)), 20)
        np.testing.assert_array_equal(actual, deployed)
        if mode == "first":
            assert np.all(np.diff(actual) >= 0)
        assert actual[-1] == current


def test_future_action_indices_unchanged():
    actions = FeatureDef(key="actions", shape=(8,), future=15)
    np.testing.assert_array_equal(_feature_indices(2, actions), np.arange(2, 18))


def test_checkpoint_padding_is_authoritative_and_old_checkpoints_keep_legacy():
    legacy = run_config()
    original = copy.deepcopy(legacy)
    assert _checkpoint_run_config({"run_config": legacy}).feature.history_padding == "current"
    assert legacy == original
    fresh = RunConfig.model_validate(run_config()).to_json_dict()
    assert _checkpoint_run_config({"run_config": fresh}).feature.history_padding == "first"


def test_invalid_padding_is_rejected():
    with pytest.raises(ValueError):
        _feature_indices(1, FeatureDef(key="state", shape=(9,), history=19), "unknown")
