"""Forward and inverse kinematics of a yaw-pitch-pitch RRR arm.

Conventions (identical to the original script in ``legacy/``):

* ``q[0]`` (theta1) - base yaw about the vertical z axis.
* ``q[1]`` (theta2) - shoulder pitch, measured up from the horizontal plane.
* ``q[2]`` (theta3) - elbow pitch, measured relative to link 2.

Link 1 is a vertical column of height ``l1``; links 2 and 3 move in the vertical plane set by
theta1. Lengths are in metres (the original script was unitless; metres are assumed).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

# Points this close to the workspace boundary are treated as on it (floating-point slack).
REACH_TOLERANCE = 1e-9


class Elbow(str, Enum):
    """Which of the two planar IK solutions to return."""

    UP = "up"  # theta3 <= 0: elbow above the shoulder-wrist line (the original script's choice)
    DOWN = "down"  # theta3 >= 0


class UnreachableError(ValueError):
    """The target lies outside the arm's workspace."""


@dataclass(frozen=True)
class ArmGeometry:
    l1: float = 1.0
    l2: float = 0.8
    l3: float = 0.6

    def __post_init__(self) -> None:
        if min(self.l1, self.l2, self.l3) <= 0:
            raise ValueError(f"link lengths must be positive, got {self}")

    @property
    def min_reach(self) -> float:
        return abs(self.l2 - self.l3)

    @property
    def max_reach(self) -> float:
        return self.l2 + self.l3


def joint_positions(q: np.ndarray, geom: ArmGeometry) -> np.ndarray:
    """Base, shoulder, elbow and tool-tip positions, shape (4, 3)."""
    t1, t2, t3 = q
    heading = np.array([np.cos(t1), np.sin(t1), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    base = np.zeros(3)
    shoulder = geom.l1 * up
    elbow = shoulder + geom.l2 * (np.cos(t2) * heading + np.sin(t2) * up)
    tip = elbow + geom.l3 * (np.cos(t2 + t3) * heading + np.sin(t2 + t3) * up)
    return np.array([base, shoulder, elbow, tip])


def forward_kinematics(q: np.ndarray, geom: ArmGeometry) -> np.ndarray:
    """Tool-tip position for joint angles ``q``."""
    return joint_positions(q, geom)[3]


def _planar_reach(p: np.ndarray, geom: ArmGeometry) -> tuple[float, float, float]:
    r = float(np.hypot(p[0], p[1]))
    s = float(p[2] - geom.l1)
    return r, s, float(np.hypot(r, s))


def is_reachable(p: np.ndarray, geom: ArmGeometry) -> bool:
    _, _, dist = _planar_reach(p, geom)
    return geom.min_reach - REACH_TOLERANCE <= dist <= geom.max_reach + REACH_TOLERANCE


def inverse_kinematics(p: np.ndarray, geom: ArmGeometry, elbow: Elbow = Elbow.UP) -> np.ndarray:
    """Joint angles that put the tool tip at ``p``.

    Returns theta1 in (-pi, pi]. Of the four solutions (2 elbow x 2 "reach over the base"), only the
    two that face the target are offered. Directly above the base (r = 0) theta1 is arbitrary and 0
    is returned - that is the shoulder singularity.
    """
    if not is_reachable(p, geom):
        _, _, dist = _planar_reach(p, geom)
        raise UnreachableError(
            f"target {np.round(p, 4).tolist()} is {dist:.4f} m from the shoulder; "
            f"reachable range is [{geom.min_reach:.4f}, {geom.max_reach:.4f}] m"
        )
    r, s, _ = _planar_reach(p, geom)
    cos_t3 = (r**2 + s**2 - geom.l2**2 - geom.l3**2) / (2 * geom.l2 * geom.l3)
    cos_t3 = float(np.clip(cos_t3, -1.0, 1.0))
    sin_t3 = np.sqrt(1.0 - cos_t3**2) * (-1.0 if elbow is Elbow.UP else 1.0)
    t3 = np.arctan2(sin_t3, cos_t3)
    t2 = np.arctan2(s, r) - np.arctan2(geom.l3 * sin_t3, geom.l2 + geom.l3 * cos_t3)
    t1 = np.arctan2(p[1], p[0])
    return np.array([t1, t2, t3])


def jacobian(q: np.ndarray, geom: ArmGeometry) -> np.ndarray:
    """Linear-velocity Jacobian d(tip)/dq, shape (3, 3).

    det J = -l2 * l3 * r * sin(theta3): singular when the arm is straight or folded (theta3 = 0, pi)
    or when the tip is on the base axis (r = 0).
    """
    t1, t2, t3 = q
    r = geom.l2 * np.cos(t2) + geom.l3 * np.cos(t2 + t3)
    dr_dt2 = -geom.l2 * np.sin(t2) - geom.l3 * np.sin(t2 + t3)
    dr_dt3 = -geom.l3 * np.sin(t2 + t3)
    dz_dt2 = geom.l2 * np.cos(t2) + geom.l3 * np.cos(t2 + t3)
    dz_dt3 = geom.l3 * np.cos(t2 + t3)
    c1, s1 = np.cos(t1), np.sin(t1)
    return np.array(
        [
            [-r * s1, c1 * dr_dt2, c1 * dr_dt3],
            [r * c1, s1 * dr_dt2, s1 * dr_dt3],
            [0.0, dz_dt2, dz_dt3],
        ]
    )
