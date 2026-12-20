"""The new IK must give the same elbow-up angles as the original script's ``inverse_kinematics``.

The legacy file runs an animation at import time, so only its link lengths and the IK function are
extracted (via ast) and executed.
"""

import ast
from pathlib import Path

import numpy as np

from rrr_arm.kinematics import ArmGeometry, Elbow, inverse_kinematics

LEGACY = Path(__file__).parents[1] / "legacy" / "quantic_infinity_sign_path_RRR_elbow.py"


def _load_legacy_ik():
    tree = ast.parse(LEGACY.read_text(encoding="utf-8"))
    wanted = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "inverse_kinematics")
        or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "(L1, L2, L3)")
    ]
    assert len(wanted) == 2
    namespace = {"np": np}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(LEGACY), "exec"), namespace)  # noqa: S102
    return namespace


def test_new_ik_matches_the_original_elbow_up_solution():
    legacy = _load_legacy_ik()
    geom = ArmGeometry(legacy["L1"], legacy["L2"], legacy["L3"])
    rng = np.random.default_rng(3)
    for _ in range(300):
        p = rng.uniform([-1.2, -1.2, 0.2], [1.2, 1.2, 1.9])
        old = legacy["inverse_kinematics"](*p)
        if old[0] is None:
            continue
        np.testing.assert_allclose(inverse_kinematics(p, geom, Elbow.UP), old, atol=1e-12)
