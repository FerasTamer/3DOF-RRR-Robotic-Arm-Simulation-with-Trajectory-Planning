"""Animation and profile figures. The arm is always drawn from forward kinematics of the IK
solution, so a wrong IK would show up as the tool tip leaving the planned path."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from rrr_arm.kinematics import ArmGeometry, joint_positions
from rrr_arm.trajectory import CartesianTrajectory, JointTrajectory

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = (BLUE, ORANGE, AQUA)
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
LINK_WIDTHS = (0.2, 0.16, 0.12)  # drawn widths of links 1-3, as in the original script
VIEW_LIMIT = 2.0

# (title, index of horizontal axis, index of vertical axis)
PROJECTIONS = (("Top view (x-y)", 0, 1), ("Front view (x-z)", 0, 2), ("Side view (y-z)", 1, 2))


def style() -> None:
    plt.rcParams.update(
        {
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def segment_corners(start: np.ndarray, end: np.ndarray, width: float) -> np.ndarray:
    """Four corners of a flat rectangle of the given width along start -> end.

    The original used perp = (-u_y, u_x, 0) without normalising it, so tilted links were drawn
    thinner than their width and the vertical column had zero width.
    """
    axis = (end - start) / np.linalg.norm(end - start)
    perp = np.cross(axis, [0.0, 0.0, 1.0])
    perp = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(perp) < 1e-9 else perp / np.linalg.norm(perp)
    half = 0.5 * width * perp
    return np.array([start + half, start - half, end - half, end + half])


def _draw_arm_frame(axes: dict, joints: np.ndarray, trail: np.ndarray) -> None:
    corners = [segment_corners(joints[i], joints[i + 1], LINK_WIDTHS[i]) for i in range(3)]
    ax3d = axes["3d"]
    ax3d.cla()
    ax3d.set(xlim=(-VIEW_LIMIT, VIEW_LIMIT), ylim=(-VIEW_LIMIT, VIEW_LIMIT), zlim=(0, VIEW_LIMIT))
    ax3d.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title="3D view")
    ax3d.view_init(elev=20, azim=45)
    for poly, color in zip(corners, SERIES, strict=True):
        ax3d.add_collection3d(Poly3DCollection([poly], facecolors=color, alpha=0.75))
    ax3d.plot(*joints.T, "o-", color=INK, lw=1.5, ms=4)
    ax3d.plot(*trail.T, color=INK_2, lw=1)
    for title, i, j in PROJECTIONS:
        ax = axes[title]
        ax.cla()
        ax.set(xlim=(-VIEW_LIMIT, VIEW_LIMIT), ylim=(0 if j == 2 else -VIEW_LIMIT, VIEW_LIMIT), title=title)
        ax.set_xlabel(f"{'xyz'[i]} (m)")
        ax.set_ylabel(f"{'xyz'[j]} (m)")
        ax.set_aspect("equal")
        for poly, color in zip(corners, SERIES, strict=True):
            ax.add_patch(plt.Polygon(poly[:, [i, j]], facecolor=color, alpha=0.75))
        ax.plot(joints[:, i], joints[:, j], "o-", color=INK, lw=1.5, ms=4)
        ax.plot(trail[:, i], trail[:, j], color=INK_2, lw=1)


def arm_figure() -> tuple[plt.Figure, dict]:
    fig = plt.figure(figsize=(12, 9))
    axes = {"3d": fig.add_subplot(221, projection="3d")}
    for k, (title, _, _) in enumerate(PROJECTIONS):
        axes[title] = fig.add_subplot(222 + k)
    return fig, axes


def draw_snapshot(joints: JointTrajectory, geom: ArmGeometry, frame: int) -> plt.Figure:
    fig, axes = arm_figure()
    tips = np.array([joint_positions(q, geom)[3] for q in joints.q])
    _draw_arm_frame(axes, joint_positions(joints.q[frame], geom), tips)
    fig.tight_layout()
    return fig


def animate(joints: JointTrajectory, geom: ArmGeometry, fps: int) -> tuple[plt.Figure, FuncAnimation]:
    fig, axes = arm_figure()
    tips = np.array([joint_positions(q, geom)[3] for q in joints.q])

    def update(frame: int) -> None:
        _draw_arm_frame(axes, joint_positions(joints.q[frame], geom), tips[: frame + 1])

    fig.tight_layout()
    anim = FuncAnimation(fig, update, frames=len(joints.t), interval=1000 / fps, blit=False)
    return fig, anim


def _profile_column(axes, t: np.ndarray, series: list[np.ndarray], names, units, ylabels) -> None:
    for ax, data, unit, ylabel in zip(axes, series, units, ylabels, strict=True):
        for k, (name, color) in enumerate(zip(names, SERIES, strict=True)):
            ax.plot(t, data[:, k], color=color, label=name)
        ax.set_ylabel(f"{ylabel} ({unit})")
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=3, fontsize=9)
    axes[-1].set_xlabel("time (s)")


def profiles_figure(cart: CartesianTrajectory, joints: JointTrajectory) -> plt.Figure:
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    _profile_column(
        axes[:, 0],
        cart.t,
        [cart.position, cart.velocity, cart.acceleration, cart.jerk],
        ("x", "y", "z"),
        ("m", "m/s", "m/s²", "m/s³"),
        ("position", "velocity", "acceleration", "jerk"),
    )
    _profile_column(
        axes[:, 1],
        joints.t,
        [joints.q, joints.dq, joints.ddq, joints.dddq],
        ("θ1 base", "θ2 shoulder", "θ3 elbow"),
        ("rad", "rad/s", "rad/s²", "rad/s³"),
        ("angle", "velocity", "acceleration", "jerk"),
    )
    axes[0, 0].set_title("Tool tip (Cartesian)", pad=10)
    axes[0, 1].set_title("Joints", pad=10)
    fig.tight_layout()
    return fig
