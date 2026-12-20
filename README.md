# 3-DOF RRR Robotic Arm: Kinematics and Trajectory Planning

A yaw-pitch-pitch (RRR) arm that traces a closed 3D "infinity loop": a curve on a vertical cylinder
whose front and side views are figure-eights. The project covers analytic forward/inverse
kinematics with both elbow branches, the velocity Jacobian and its singularities, and a
**path + quintic time-scaling** planner that starts and stops the arm at rest. It also includes a
4-view animation and the Cartesian and joint position/velocity/acceleration/jerk profiles.

![Arm tracing the infinity loop](docs/animation.gif)

> **About this version.** The project started as a single script, kept unchanged in
> [`legacy/`](legacy/quantic_infinity_sign_path_RRR_elbow.py). The original demo video shows that version:
> [demo video](https://drive.google.com/drive/folders/15KsCwkXw3NV754AeBbRpT003gau1F_N0).
> In 2026 I reviewed it, found the defects listed under [What was wrong in the original](#what-was-wrong-in-the-original-and-how-it-was-fixed),
> and restructured it into a tested package. The arm, the path and the IK formula are unchanged; a test
> checks that the new IK reproduces the original function exactly.

## Kinematics

Joint conventions: θ1 is the base yaw about z, θ2 the shoulder pitch measured from the horizontal,
and θ3 the elbow pitch relative to link 2. Link lengths are l1 = 1.0, l2 = 0.8 and l3 = 0.6. The
original script was unitless; metres are assumed here.

**Forward kinematics** ([`rrr_arm/kinematics.py`](rrr_arm/kinematics.py))

```
r = l2 cos θ2 + l3 cos(θ2 + θ3)            (horizontal reach)
x = r cos θ1,   y = r sin θ1,   z = l1 + l2 sin θ2 + l3 sin(θ2 + θ3)
```

**Inverse kinematics** (analytic). With r = √(x² + y²) and s = z − l1:

```
cos θ3 = (r² + s² − l2² − l3²) / (2 l2 l3)
θ3 = atan2(∓√(1 − cos² θ3), cos θ3)        − : elbow-up (default, as in the original),  + : elbow-down
θ2 = atan2(s, r) − atan2(l3 sin θ3, l2 + l3 cos θ3)
θ1 = atan2(y, x)
```

* **Workspace.** A target is reachable when |l2 − l3| ≤ √(r² + s²) ≤ l2 + l3, a spherical shell
  around the shoulder. Outside it, `inverse_kinematics` raises `UnreachableError` with the distance
  and the valid range. The original returned `None`, which the later NumPy code could not handle.
* **Solutions offered.** Two of the four are returned: elbow-up and elbow-down, both facing the
  target. The two "reach over the base" solutions (θ1 + π) are not.
* **Jacobian and singularities.** det J = −l2·l3·r·sin θ3. The arm is singular when it is
  fully stretched or folded (θ3 = 0 or π) and when the tip is on the base axis (r = 0, where θ1 is
  undefined). The test path stays well clear of all three: the normalised |det J| along it is never
  below 0.53.

![Workspace section and distance from singularity](docs/workspace.png)

## Trajectory planning

The motion is split into a **geometric path** and a **time scaling**:

* Path: p(φ) = (R cos φ, R sin φ, h + A sin 2φ), with R = 0.8 m, h = 1.2 m and A = 0.2 m. It is the
  same curve as in the original script, for φ ∈ [0, 2π], which closes the loop exactly.
* Time scaling: φ(t) = 2π·s(t/T), using the quintic s(τ) = 10τ³ − 15τ⁴ + 6τ⁵. Velocity and
  acceleration are zero at both ends.
* Cartesian velocity, acceleration and jerk come from the chain rule. For example,
  v = p′(φ)·φ̇ and a = p″·φ̇² + p′·φ̈. They are analytic, not finite differences.
* Joint angles come from IK at each sample, with θ1 unwrapped. Joint velocities come from the
  Jacobian, q̇ = J⁻¹ v. Joint acceleration and jerk are finite differences of q̇.

![Cartesian and joint profiles](docs/profiles.png)

## What was wrong in the original, and how it was fixed

| # | Original behaviour | Consequence | Fix |
|---|---|---|---|
| 1 | `quintic_trajectory()` was defined but never called. The path was sampled at a constant 1 rad/s from t = 0 | The README promised quintic motion. The arm actually started at **0.89 m/s** in zero time, an infinite acceleration | Quintic time scaling of the path parameter. Speed and acceleration are 0 at start and end |
| 2 | θ1 = atan2(y, x) without unwrapping | θ1 jumps by 2π twice per run, and the plotted joint velocity shows a **93 rad/s spike** that the arm never makes | `np.unwrap`. Peak \|θ̇1\| is now 1.18 rad/s |
| 3 | The path ran for t ∈ [0, 10] rad, about 1.6 turns | The "loop" ended **1.55 m** from where it started | One exact turn, φ ∈ [0, 2π]. Closure error is 2 × 10⁻¹⁶ m |
| 4 | No forward kinematics. The tool tip was drawn at the *target* point | The animation could not reveal an IK error | FK added. The arm is drawn from FK(IK(p)). Round-trip error is 5.6 × 10⁻¹⁶ m |
| 5 | An unreachable point returned `(None, None, None)` | `np.isnan` fails on an object array, so the script crashes on any path outside the workspace | `UnreachableError` names the first bad sample and the valid reach range |
| 6 | Link rectangles used an un-normalised perpendicular | Tilted links were drawn too thin, and the vertical column had zero width | Unit perpendicular, with a fallback for vertical links |
| 7 | Profile plots had no units, and joint velocities were finite differences of wrapped angles | Hard to read, and wrong at the wrap points | Units on every axis. Joint velocity comes from the Jacobian |

![Original vs revised timing](docs/original_vs_revised.png)

All numbers above are regenerated by `experiments/make_figures.py` into [`docs/results.md`](docs/results.md).

## Verification

`pytest` runs 27 tests:

* **FK/IK:** FK(IK(p)) = p for random reachable points on both elbow branches. IK(FK(q)) = q.
  Elbow-up puts the elbow above elbow-down. Unreachable targets raise. Points on the workspace
  boundary are accepted.
* **Jacobian:** it matches central finite differences of FK, and it is singular for a straight arm.
* **Trajectory:** the quintic boundary conditions hold, and each derivative matches the numerical
  derivative of the level below. The loop closes, and the side view self-intersects (the figure-eight).
  The trajectory starts and ends at rest. Joint angles have no 2π jumps, and J·q̇ reproduces the
  Cartesian velocity.
* **Original equivalence:** the IK function is parsed out of the unchanged legacy script and must give
  the same angles as the new elbow-up IK.

## Running it

```bash
pip install -r requirements.txt
python simulate.py                       # animation, then the profile plots
python simulate.py --elbow down          # the other IK branch
python simulate.py --save arm.gif        # or arm.mp4 (needs ffmpeg)
python experiments/make_figures.py --gif # regenerate docs/

pip install -r requirements-dev.txt
pytest && ruff check . && ruff format --check .
```

## Layout

```
rrr_arm/kinematics.py    FK, IK (both elbows), reachability, Jacobian
rrr_arm/trajectory.py    infinity-loop path, quintic time scaling, Cartesian -> joint trajectory
rrr_arm/plots.py         4-view animation and profile figures (arm drawn from FK)
simulate.py              command-line entry point
experiments/             figure and results generation
legacy/                  the original script, unchanged
tests/                   pytest suite
```

## Limitations

* **Kinematics only.** There are no masses, torques, actuator limits or feedback control. The arm
  follows the planned joint trajectory exactly, so there is no tracking error to report. Dynamics
  (recursive Newton-Euler) and computed-torque/adaptive control are the subject of a follow-up project,
  [robot-arm-dynamics-control](https://github.com/FerasTamer/robot-arm-dynamics-control).
* Joint limits are not modelled. The path only needs θ2 ∈ [0.77, 1.18] rad and θ3 ∈ [−1.96, −1.78] rad, but
  nothing would stop a different path from asking for impossible angles.
* Joint acceleration and jerk are finite differences of the analytic joint velocity, so they are
  accurate to O(Δt²) rather than exact.
* The links are drawn as flat rectangles. When a link plane is edge-on to one of the 2D views, that
  view shows only the centre line.
