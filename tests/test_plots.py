import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from rrr_arm.plots import segment_corners  # noqa: E402


@pytest.mark.parametrize(
    "end", [np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.3, 0.9]), np.array([0.6, 0.0, 0.0])]
)
def test_segment_has_the_requested_width_at_any_tilt(end):
    corners = segment_corners(np.zeros(3), end, 0.2)
    assert np.linalg.norm(corners[0] - corners[1]) == pytest.approx(0.2)
    assert np.linalg.norm(corners[3] - corners[2]) == pytest.approx(0.2)
    np.testing.assert_allclose(corners[[2, 3]].mean(axis=0), end)
