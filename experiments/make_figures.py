"""Regenerate every figure in docs/ and the numbers quoted in the README (docs/results.md).

python experiments/make_figures.py            # figures + results.md
python experiments/make_figures.py --gif      # also the README animation (slower)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rrr_arm import plots  # noqa: E402
from rrr_arm.kinematics import (  # noqa: E402
    ArmGeometry,
    Elbow,
    forward_kinematics,
    inverse_kinematics,
    jacobian,
    joint_positions,
)
from rrr_arm.trajectory import (  # noqa: E402
    CartesianTrajectory,
    InfinityLoop,
    as_built_trajectory,
    cartesian_trajectory,
    joint_trajectory,
)

LOG = logging.getLogger("make_figures")
DOCS = Path(__file__).resolve().parents[1] / "docs"
DURATION, FPS, GIF_FPS = 10.0, 30, 15
GEOM, PATH = ArmGeometry(), InfinityLoop()


def legacy_joint_angles(cart: CartesianTrajectory) -> tuple[np.ndarray, np.ndarray]:
    """What the original script plotted: raw atan2 angles (no unwrap) and np.gradient velocities."""
    q = np.array([inverse_kinematics(p, GEOM, Elbow.UP) for p in cart.position])
    return q, np.gradient(q, cart.t, axis=0)


def comparison_figure(old: CartesianTrajectory, new: CartesianTrajectory, new_dq: np.ndarray, new_q):
    old_q, old_dq = legacy_joint_angles(old)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    kw_old = {"color": plots.INK_2, "ls": "--", "lw": 1.5, "label": "original script"}
    kw_new = {"color": plots.BLUE, "label": "revised (quintic + unwrap)"}
    axes[0, 0].plot(old.t, old_q[:, 0], **kw_old)
    axes[0, 0].plot(new.t, new_q[:, 0], **kw_new)
    axes[0, 0].set(title="Base angle θ1", ylabel="rad")
    axes[0, 1].plot(old.t, old_dq[:, 0], **kw_old)
    axes[0, 1].plot(new.t, new_dq[:, 0], **kw_new)
    peak = np.abs(old_dq[:, 0]).max()
    axes[0, 1].set(title="Base velocity dθ1/dt", ylabel="rad/s", ylim=(-2, 4))
    t_spike = old.t[np.argmax(np.abs(old_dq[:, 0]))]
    axes[0, 1].annotate(
        f"atan2 wrap: {peak:.0f} rad/s spike\n(off scale)",
        xy=(t_spike, 4),
        xytext=(t_spike + 0.6, 2.8),
        fontsize=9,
        color=plots.INK,
        arrowprops={"arrowstyle": "->", "color": plots.INK_2},
    )
    for ax, attr, unit in [(axes[1, 0], "velocity", "m/s"), (axes[1, 1], "acceleration", "m/s²")]:
        ax.plot(old.t, np.linalg.norm(getattr(old, attr), axis=1), **kw_old)
        ax.plot(new.t, np.linalg.norm(getattr(new, attr), axis=1), **kw_new)
        ax.set(title=f"Tool-tip {attr} magnitude", ylabel=unit, xlabel="time (s)")
        ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def workspace_figure(cart: CartesianTrajectory, q: np.ndarray):
    fig, (ax_ws, ax_det) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    ang = np.linspace(-np.pi / 2, np.pi / 2, 200)
    for reach, label in [(GEOM.max_reach, "max reach"), (GEOM.min_reach, "min reach")]:
        ax_ws.plot(reach * np.cos(ang), GEOM.l1 + reach * np.sin(ang), color=plots.INK_2, lw=1, ls="--")
        ax_ws.annotate(label, (reach * 0.72, GEOM.l1 + reach * 0.72), fontsize=8, color=plots.INK_2)
    r = np.hypot(cart.position[:, 0], cart.position[:, 1])
    poses = [
        (int(np.argmax(cart.position[:, 2])), plots.BLUE, "highest"),
        (int(np.argmin(cart.position[:, 2])), plots.ORANGE, "lowest"),
    ]
    for frame, color, name in poses:
        pts = joint_positions(q[frame], GEOM)
        ax_ws.plot(
            np.hypot(pts[:, 0], pts[:, 1]),
            pts[:, 2],
            "o-",
            color=color,
            lw=2,
            ms=5,
            label=f"elbow-up pose at {name} point",
        )
    ax_ws.plot(r, cart.position[:, 2], color=plots.INK, lw=4, solid_capstyle="round", label="path (r, z)")
    ax_ws.set(xlabel="horizontal reach r (m)", ylabel="z (m)", title="Workspace section (r-z)")
    ax_ws.set_aspect("equal")
    ax_ws.legend(loc="lower left", fontsize=8)
    det = np.array([abs(np.linalg.det(jacobian(qi, GEOM))) for qi in q])
    det_best = GEOM.l2 * GEOM.l3 * GEOM.max_reach  # loose upper bound: r <= l2 + l3, |sin θ3| <= 1
    ax_det.plot(cart.t, det / det_best, color=plots.BLUE)
    ax_det.set(
        xlabel="time (s)", ylabel="|det J| / (l2·l3·(l2+l3))", ylim=(0, 1), title="Distance from singularity"
    )
    ax_det.annotate(
        "0 = singular (arm straight, folded,\nor tip on the base axis)",
        (0.2, 0.05),
        fontsize=8,
        color=plots.INK_2,
    )
    fig.tight_layout()
    return fig, det.min()


def write_results(cart, joints, old) -> None:
    tips = np.array([forward_kinematics(q, GEOM) for q in joints.q])
    v_jac = np.array([jacobian(q, GEOM) @ dq for q, dq in zip(joints.q, joints.dq, strict=True)])
    _, old_dq = legacy_joint_angles(old)
    rows = [
        (
            "IK round-trip error max |FK(IK(p)) - p| along the path",
            f"{np.abs(tips - cart.position).max():.1e} m",
        ),
        ("Jacobian velocity check max |J dq - v|", f"{np.abs(v_jac - cart.velocity).max():.1e} m/s"),
        ("Loop closure |p(T) - p(0)|", f"{np.linalg.norm(cart.position[-1] - cart.position[0]):.1e} m"),
        ("Original script: loop closure", f"{np.linalg.norm(old.position[-1] - old.position[0]):.2f} m"),
        ("Original script: tool-tip speed at t = 0", f"{np.linalg.norm(old.velocity[0]):.2f} m/s"),
        ("Original script: peak |dθ1/dt| (atan2 wrap artefact)", f"{np.abs(old_dq[:, 0]).max():.1f} rad/s"),
        (
            "Revised: peak |dθ1/dt|, |dθ2/dt|, |dθ3/dt|",
            ", ".join(f"{v:.2f}" for v in np.abs(joints.dq).max(axis=0)) + " rad/s",
        ),
        ("Revised: peak tool-tip speed", f"{np.linalg.norm(cart.velocity, axis=1).max():.2f} m/s"),
    ]
    lines = [
        "# Generated by experiments/make_figures.py - do not edit by hand",
        "",
        "| Quantity | Value |",
        "|---|---|",
        *[f"| {k.replace('|', chr(92) + '|')} | {v.replace('|', chr(92) + '|')} |" for k, v in rows],
        "",
    ]
    (DOCS / "results.md").write_text("\n".join(lines), encoding="utf-8")
    for k, v in rows:
        LOG.info("%s: %s", k, v)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gif", action="store_true", help="also render docs/animation.gif")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    plots.style()
    DOCS.mkdir(exist_ok=True)

    cart = cartesian_trajectory(PATH, DURATION, FPS)
    joints = joint_trajectory(cart, GEOM, Elbow.UP)
    old = as_built_trajectory(PATH, DURATION, FPS)

    plots.profiles_figure(cart, joints).savefig(DOCS / "profiles.png", dpi=110, bbox_inches="tight")
    comparison_figure(old, cart, joints.dq, joints.q).savefig(
        DOCS / "original_vs_revised.png", dpi=110, bbox_inches="tight"
    )
    fig, det_min = workspace_figure(cart, joints.q)
    fig.savefig(DOCS / "workspace.png", dpi=110, bbox_inches="tight")
    LOG.info("min normalised |det J| along path: %.3f", det_min / (GEOM.l2 * GEOM.l3 * GEOM.max_reach))
    plots.draw_snapshot(joints, GEOM, len(joints.t) * 3 // 8).savefig(DOCS / "arm_views.png", dpi=90)
    write_results(cart, joints, old)

    if args.gif:
        gif_joints = joint_trajectory(cartesian_trajectory(PATH, DURATION, GIF_FPS), GEOM, Elbow.UP)
        fig, anim = plots.animate(gif_joints, GEOM, GIF_FPS)
        fig.set_size_inches(9, 6.75)
        anim.save(DOCS / "animation.gif", writer="pillow", fps=GIF_FPS, dpi=60)
    plt.close("all")
    LOG.info("figures written to %s", DOCS)


if __name__ == "__main__":
    main()
