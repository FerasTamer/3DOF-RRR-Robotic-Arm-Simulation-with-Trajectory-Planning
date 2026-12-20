import numpy as np
import pytest

from rrr_arm.kinematics import (
    ArmGeometry,
    Elbow,
    UnreachableError,
    forward_kinematics,
    inverse_kinematics,
    is_reachable,
    jacobian,
    joint_positions,
)

GEOM = ArmGeometry()
RNG = np.random.default_rng(7)


def _random_reachable_points(n: int) -> np.ndarray:
    points = []
    while len(points) < n:
        p = RNG.uniform([-1.3, -1.3, -0.2], [1.3, 1.3, 2.3])
        dist = np.hypot(np.hypot(p[0], p[1]), p[2] - GEOM.l1)
        if 0.25 < dist < 1.35 and np.hypot(p[0], p[1]) > 0.05:
            points.append(p)
    return np.array(points)


def test_geometry_rejects_non_positive_lengths():
    with pytest.raises(ValueError):
        ArmGeometry(l1=1.0, l2=0.0, l3=0.6)


def test_zero_configuration_points_straight_out():
    np.testing.assert_allclose(forward_kinematics(np.zeros(3), GEOM), [1.4, 0.0, 1.0])


def test_joint_positions_respect_link_lengths():
    q = np.array([0.3, 0.7, -1.1])
    base, shoulder, elbow, tip = joint_positions(q, GEOM)
    assert np.linalg.norm(shoulder - base) == pytest.approx(GEOM.l1)
    assert np.linalg.norm(elbow - shoulder) == pytest.approx(GEOM.l2)
    assert np.linalg.norm(tip - elbow) == pytest.approx(GEOM.l3)
    np.testing.assert_allclose(tip, forward_kinematics(q, GEOM))


@pytest.mark.parametrize("elbow", list(Elbow))
def test_fk_of_ik_returns_the_target(elbow):
    for p in _random_reachable_points(200):
        np.testing.assert_allclose(
            forward_kinematics(inverse_kinematics(p, GEOM, elbow), GEOM), p, atol=1e-12
        )


@pytest.mark.parametrize(("elbow", "sign"), [(Elbow.UP, -1.0), (Elbow.DOWN, 1.0)])
def test_ik_of_fk_recovers_the_joint_angles(elbow, sign):
    checked = 0
    while checked < 200:
        q = np.array([RNG.uniform(-3.0, 3.0), RNG.uniform(-1.4, 1.4), sign * RNG.uniform(0.1, 3.0)])
        if GEOM.l2 * np.cos(q[1]) + GEOM.l3 * np.cos(q[1] + q[2]) < 0.05:
            continue  # tip behind the base axis: a "reach-over" solution IK deliberately does not return
        checked += 1
        np.testing.assert_allclose(inverse_kinematics(forward_kinematics(q, GEOM), GEOM, elbow), q, atol=1e-9)


def test_elbow_up_puts_the_elbow_above_elbow_down():
    p = np.array([0.8, 0.0, 1.2])
    z_up = joint_positions(inverse_kinematics(p, GEOM, Elbow.UP), GEOM)[2][2]
    z_down = joint_positions(inverse_kinematics(p, GEOM, Elbow.DOWN), GEOM)[2][2]
    assert z_up > z_down


@pytest.mark.parametrize("p", [[2.0, 0.0, 1.0], [0.0, 0.1, 1.0], [0.0, 0.0, 3.0]])
def test_unreachable_targets_raise(p):
    assert not is_reachable(np.array(p), GEOM)
    with pytest.raises(UnreachableError):
        inverse_kinematics(np.array(p), GEOM)


def test_workspace_boundary_is_reachable():
    assert is_reachable(np.array([1.4, 0.0, 1.0]), GEOM)
    assert is_reachable(np.array([0.2, 0.0, 1.0]), GEOM)
    # At full stretch sin(theta3) = sqrt(1 - c^2) turns 1e-16 rounding in c into ~1e-8 rad: the IK is
    # ill-conditioned at the singularity, so only ~sqrt(machine eps) accuracy is possible there.
    np.testing.assert_allclose(
        inverse_kinematics(np.array([1.4, 0.0, 1.0]), GEOM), [0.0, 0.0, 0.0], atol=1e-7
    )


def test_jacobian_matches_finite_differences():
    q = np.array([0.4, 0.5, -1.2])
    eps = 1e-6
    numeric = np.column_stack(
        [
            (forward_kinematics(q + eps * e, GEOM) - forward_kinematics(q - eps * e, GEOM)) / (2 * eps)
            for e in np.eye(3)
        ]
    )
    np.testing.assert_allclose(jacobian(q, GEOM), numeric, atol=1e-8)


def test_jacobian_is_singular_when_arm_is_straight():
    assert abs(np.linalg.det(jacobian(np.array([0.2, 0.3, 0.0]), GEOM))) < 1e-12
