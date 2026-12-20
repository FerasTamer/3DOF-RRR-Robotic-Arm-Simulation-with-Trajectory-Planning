import numpy as np
import pytest

from rrr_arm.kinematics import ArmGeometry, Elbow, UnreachableError, forward_kinematics, jacobian
from rrr_arm.trajectory import (
    InfinityLoop,
    as_built_trajectory,
    cartesian_trajectory,
    joint_trajectory,
    quintic_time_scaling,
)

GEOM = ArmGeometry()
T = 10.0


def _grad(values, t):
    return np.gradient(values, t, axis=0)


def test_quintic_starts_and_ends_at_rest():
    s, ds, dds, _ = quintic_time_scaling(np.array([0.0, T]), T)
    np.testing.assert_allclose(s, [0.0, 1.0])
    np.testing.assert_allclose(ds, [0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(dds, [0.0, 0.0], atol=1e-15)


def test_quintic_derivatives_are_consistent():
    t = np.linspace(0.0, T, 20001)
    s, ds, dds, ddds = quintic_time_scaling(t, T)
    for f, df in [(s, ds), (ds, dds), (dds, ddds)]:
        np.testing.assert_allclose(_grad(f, t)[1:-1], df[1:-1], atol=1e-6)
    assert ds.max() == pytest.approx(1.875 / T)


def test_quintic_rejects_non_positive_duration():
    with pytest.raises(ValueError):
        quintic_time_scaling(np.zeros(1), 0.0)


def test_infinity_loop_is_closed_and_its_derivatives_are_consistent():
    loop = InfinityLoop()
    phi = np.linspace(0.0, 2 * np.pi, 40001)
    p, dp, ddp, dddp = loop.derivatives(phi)
    np.testing.assert_allclose(p[0], p[-1], atol=1e-12)
    for f, df in [(p, dp), (dp, ddp), (ddp, dddp)]:
        np.testing.assert_allclose(_grad(f, phi)[1:-1], df[1:-1], atol=1e-6)


def test_infinity_loop_side_view_is_a_figure_eight():
    # y-z projection crosses itself at the loop centre: phi = 0 and phi = pi share (y, z).
    p, *_ = InfinityLoop().derivatives(np.array([0.0, np.pi]))
    np.testing.assert_allclose(p[0, 1:], p[1, 1:], atol=1e-12)
    assert p[0, 0] == pytest.approx(-p[1, 0])


def test_cartesian_trajectory_starts_and_ends_at_rest_and_closes():
    traj = cartesian_trajectory(InfinityLoop(), T, fps=200)
    np.testing.assert_allclose(traj.position[0], traj.position[-1], atol=1e-12)
    for series in (traj.velocity, traj.acceleration):
        np.testing.assert_allclose(series[[0, -1]], 0.0, atol=1e-12)
    for f, df in [
        (traj.position, traj.velocity),
        (traj.velocity, traj.acceleration),
        (traj.acceleration, traj.jerk),
    ]:
        np.testing.assert_allclose(_grad(f, traj.t)[2:-2], df[2:-2], atol=2e-4)


def test_as_built_trajectory_reproduces_the_original_open_loop():
    traj = as_built_trajectory(InfinityLoop(), T, fps=30)
    assert len(traj.t) == 300
    np.testing.assert_allclose(traj.velocity[0], [0.0, 0.8, 0.4])  # starts moving at full speed
    assert np.linalg.norm(traj.position[-1] - traj.position[0]) > 0.5  # 10 rad is not a closed loop


def test_joint_trajectory_is_continuous_and_matches_the_cartesian_path():
    cart = cartesian_trajectory(InfinityLoop(), T, fps=200)
    joints = joint_trajectory(cart, GEOM, Elbow.UP)
    assert np.abs(np.diff(joints.q, axis=0)).max() < 0.05  # no 2*pi atan2 jumps
    tips = np.array([forward_kinematics(q, GEOM) for q in joints.q])
    np.testing.assert_allclose(tips, cart.position, atol=1e-12)
    np.testing.assert_allclose(joints.dq[[0, -1]], 0.0, atol=1e-12)
    np.testing.assert_allclose(_grad(joints.q, joints.t)[2:-2], joints.dq[2:-2], atol=1e-3)
    v = np.array([jacobian(q, GEOM) @ dq for q, dq in zip(joints.q, joints.dq, strict=True)])
    np.testing.assert_allclose(v, cart.velocity, atol=1e-12)


def test_joint_trajectory_rejects_a_path_outside_the_workspace():
    cart = cartesian_trajectory(InfinityLoop(radius=2.0), T, fps=30)
    with pytest.raises(UnreachableError):
        joint_trajectory(cart, GEOM)
