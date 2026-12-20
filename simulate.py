"""Animate the RRR arm tracing the infinity loop, then show its Cartesian and joint profiles.

python simulate.py                       # elbow-up, 10 s, 30 fps
python simulate.py --elbow down          # the other IK branch
python simulate.py --save arm.mp4        # needs ffmpeg on PATH (.gif works without it)
"""

from __future__ import annotations

import argparse
import logging

import matplotlib.pyplot as plt

from rrr_arm import plots
from rrr_arm.kinematics import ArmGeometry, Elbow, UnreachableError
from rrr_arm.trajectory import InfinityLoop, cartesian_trajectory, joint_trajectory

LOG = logging.getLogger("simulate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--duration", type=float, default=10.0, help="time for one loop, s (default 10)")
    parser.add_argument("--fps", type=int, default=30, help="frames per second (default 30)")
    parser.add_argument("--elbow", choices=[e.value for e in Elbow], default=Elbow.UP.value)
    parser.add_argument(
        "--save", metavar="FILE", help="save the animation (.mp4 or .gif) instead of showing it"
    )
    args = parser.parse_args()
    if args.duration <= 0 or args.fps <= 0:
        parser.error("--duration and --fps must be positive")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    geom = ArmGeometry()
    cart = cartesian_trajectory(InfinityLoop(), args.duration, args.fps)
    try:
        joints = joint_trajectory(cart, geom, Elbow(args.elbow))
    except UnreachableError as exc:
        raise SystemExit(f"path leaves the workspace: {exc}") from exc

    plots.style()
    fig, anim = plots.animate(joints, geom, args.fps)
    if args.save:
        writer = "pillow" if args.save.lower().endswith(".gif") else "ffmpeg"
        LOG.info("rendering %d frames to %s ...", len(joints.t), args.save)
        anim.save(args.save, writer=writer, fps=args.fps)
        plt.close(fig)
        return
    plt.show()
    plots.profiles_figure(cart, joints)
    plt.show()


if __name__ == "__main__":
    main()
