from __future__ import annotations

import numpy as np
import pytest

from preprocessing.rebuild_external_crop_dataset import crop_resize as conversion_crop
from scripts.policies.fanuc_policy_runtime import crop_resize as runtime_crop


def test_external_crop_matches_between_conversion_and_runtime() -> None:
    y, x = np.mgrid[:480, :640]
    frame = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    roi = (160, 160, 320, 320)

    converted = conversion_crop(frame, 256, roi)
    deployed = runtime_crop(frame, 256, roi)

    assert converted.shape == (256, 256, 3)
    np.testing.assert_array_equal(converted, deployed)


@pytest.mark.parametrize(
    "roi",
    [(-1, 0, 320, 320), (160, 160, 321, 320), (400, 160, 320, 320)],
)
def test_external_crop_rejects_invalid_roi(roi: tuple[int, int, int, int]) -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        conversion_crop(frame, 256, roi)
