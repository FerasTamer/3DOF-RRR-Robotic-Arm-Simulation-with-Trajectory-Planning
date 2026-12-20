"""Cartesian path, quintic time scaling, and the joint-space trajectory that follows from them.

The planner is "path + time scaling": a closed geometric path p(phi), phi in [0, 2*pi], is traversed
with phi(t) = 2*pi * s(t), where s(t) is the quintic 10 tau^3 - 15 tau^4 + 6 tau^5 (tau = t / T).
The arm therefore starts and stops at rest with zero acceleration, and the loop closes exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rrr_arm.kinematics import ArmGeometry, Elbow, UnreachableError, inverse_kinematics, jacobian

FULL_TURN = 2.0 * np.pi


def quintic_time_scaling(t: np.ndarray, duration: float) -> tuple[np.ndarray, ...]:
    """s(t) rising from 0 to 1 with zero velocity and acceleration at both ends, and its derivatives."""
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    tau = np.clip(np.asarray(t, dtype=float) / duration, 0.0, 1.0)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / duration
    dds = (60 * tau - 180 * tau**2 + 120 * tau**3) / duration**2
    ddds = (60 - 360 * tau + 360 * tau**2) / duration**3
    return s, ds, dds, ddds


@dataclass(frozen=True)
class InfinityLoop:
    """The original script's path: a loop on a vertical cylinder whose side view is an infinity sign.

    x = R cos(phi), y = R sin(phi), z = h + A sin(2 phi). Seen from the side (y-z plane) the curve
    crosses itself at phi = 0 and phi = pi, which is the figure-eight that gave the script its name.
    """

    radius: float = 0.8
    height: float = 1.2
    amplitude: float = 0.2

    def derivatives(self, phi: np.ndarray) -> tuple[np.ndarray, ...]:
        """Position and its first three derivatives with respect to phi, each shape (N, 3)."""
        phi = np.asarray(phi, dtype=float)
        rad, amp = self.radius, self.amplitude
        c, s, c2, s2 = np.cos(phi), np.sin(phi), np.cos(2 * phi), np.sin(2 * phi)
        p = np.column_stack([rad * c, rad * s, self.height + amp * s2])
        dp = np.column_stack([-rad * s, rad * c, 2 * amp * c2])
        ddp = np.column_stack([-rad * c, -rad * s, -4 * amp * s2])
        dddp = np.column_stack([rad * s, -rad * c, -8 * amp * c2])
        return p, dp, ddp, dddp


@dataclass(frozen=True)
class CartesianTrajectory:
    t: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    jerk: np.ndarray


@dataclass(frozen=True)
class JointTrajectory:
    t: np.ndarray
    q: np.ndarray  # rad
    dq: np.ndarray  # rad/s
    ddq: np.ndarray  # rad/s^2
    dddq: np.ndarray  # rad/s^3


def _time_grid(duration: float, fps: int) -> np.ndarray:
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return np.linspace(0.0, duration, int(round(duration * fps)) + 1)


def _compose(path: InfinityLoop, t: np.ndarray, phi: tuple[np.ndarray, ...]) -> CartesianTrajectory:
    """Chain rule for p(phi(t)) up to the third time derivative."""
    ph, dph, ddph, dddph = (np.asarray(x)[:, None] for x in phi)
    p, dp, ddp, dddp = path.derivatives(ph[:, 0])
    velocity = dp * dph
    acceleration = ddp * dph**2 + dp * ddph
    jerk = dddp * dph**3 + 3 * ddp * dph * ddph + dp * dddph
    return CartesianTrajectory(t, p, velocity, acceleration, jerk)


def cartesian_trajectory(
    path: InfinityLoop, duration: float, fps: int = 30, turns: float = 1.0
) -> CartesianTrajectory:
    """Traverse ``turns`` full loops of ``path`` in ``duration`` seconds with quintic time scaling."""
    t = _time_grid(duration, fps)
    s, ds, dds, ddds = quintic_time_scaling(t, duration)
    k = FULL_TURN * turns
    return _compose(path, t, (k * s, k * ds, k * dds, k * ddds))


def as_built_trajectory(path: InfinityLoop, duration: float, fps: int = 30) -> CartesianTrajectory:
    """The original script's timing: phi = t (1 rad/s from t = 0), sampled with linspace(0, T, T*fps).

    Kept only for the before/after comparison; it starts at full speed and does not close the loop.
    """
    t = np.linspace(0.0, duration, int(duration * fps))
    ones, zeros = np.ones_like(t), np.zeros_like(t)
    return _compose(path, t, (t, ones, zeros, zeros))


def joint_trajectory(
    cart: CartesianTrajectory, geom: ArmGeometry, elbow: Elbow = Elbow.UP
) -> JointTrajectory:
    """Joint angles by IK, joint velocities by the Jacobian, higher derivatives numerically.

    theta1 is unwrapped so that crossing the -x axis does not show up as a 2*pi jump. Raises
    UnreachableError (naming the first bad sample) if any point is outside the workspace.
    """
    q = np.empty_like(cart.position)
    for i, p in enumerate(cart.position):
        try:
            q[i] = inverse_kinematics(p, geom, elbow)
        except UnreachableError as exc:
            raise UnreachableError(f"sample {i} at t = {cart.t[i]:.3f} s: {exc}") from exc
    q = np.unwrap(q, axis=0)
    dq = np.array([np.linalg.solve(jacobian(qi, geom), vi) for qi, vi in zip(q, cart.velocity, strict=True)])
    ddq = np.gradient(dq, cart.t, axis=0)
    dddq = np.gradient(ddq, cart.t, axis=0)
    return JointTrajectory(cart.t, q, dq, ddq, dddq)
