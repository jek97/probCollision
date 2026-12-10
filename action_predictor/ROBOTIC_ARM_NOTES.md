# Robotic arm: design notes (to implement)

Notes gathered while building `lqgmp_obstacles.py`, for a manipulation counterpart of the
mobile-robot estimator. Nothing here is implemented yet.

## 1. Goal and overall design

A mobile manipulator alternates two kinds of actions:

- **drive**: the base moves, the arm is stowed. Handled by the current 2D script
  (`lqgmp_obstacles.py` with a mobile robot model).
- **manipulate**: the base is stationary, the arm moves. Handled by a new 3D script, as an
  *episode of manipulation* that starts from an uncertain configuration and runs a joint-space
  plan among 3D obstacles approximated from meshes.

Each action returns the same kind of result: a set of outcomes (one per obstacle hit, one for
reaching the end), each with a probability, a mean and a covariance, plus the expected time of
collision. The "end reached" outcome of one action is the starting distribution of the next.

Trade-off (agreed):

- **kept**: modularity (2D driving and 3D manipulation are independent pieces), and efficiency
  (the 3D machinery only runs during manipulation);
- **lost**: moving base and arm at the same time. A single model with base + arm controls both
  active would also fit the framework, if needed later.

Chaining, as ProbLog would use it:

```
P(drive and manipulation succeed) = P(drive ends without collision)
                                  x P(arm episode succeeds | start = drive's end outcome)
```

The drive's end outcome is already conditioned on "no collision", so the arm episode correctly
starts "given that the drive succeeded". Every collision outcome is a separate failure branch.

The original LQG-MP paper (van den Berg, Abbeel, Goldberg) includes a manipulator example. The
estimator itself (linearisation along the plan, LQR + Kalman, propagation of the joint
Gaussian of [true state; estimate]) does not care what the state means, so it carries over
unchanged. What changes is how a state is turned into collision geometry.

## 2. State, dynamics, sensors of the arm episode

- **State**: `[base pose (x, y, theta); joint angles q_1 .. q_n]`.
  - Keep the base pose in the state, uncertain but static: a base error of 5 cm and 2 deg
    becomes several cm at the end effector, usually more than the joint encoders contribute.
  - Base: no control, `x' = x` (it simply stays where it is).
  - Arm: kinematic model, control = joint velocities: `q' = q + dt (u + m)`.
- **Sensors**: joint encoders (very accurate: small noise), optionally a camera tracking the
  end effector. If GPS or other base sensors keep working while stationary, they can shrink
  the base uncertainty during the episode (optional).
- **LQR weights**: the base is not controllable here (zero weight, as for the battery in
  `diffdrive_battery.py`); the arm joints are tracked.
- **Collision targets**: the arm links, against 3D obstacles; the base footprint against the
  floor plan (2D, as today).

## 3. Initial distribution (already implemented in lqgmp_obstacles.py)

`compute_collision_outcomes(..., init=(mean, cov))`, CLI `--init file.json`,
`--save-end file.json`. Accepted forms (see `initial_distribution()`):

- `init=None`: the paper's default, plan start with uncertainty P0, estimate exact.
- XDIM entries, "the robot believes it is at `mean`, true state N(mean, cov)": use this when
  the plan is computed **online** from the robot's actual estimate.
- 2*XDIM entries, a full joint Gaussian of [true state; estimate], e.g. a previous action's
  `result["survival"]`: use this to predict a **sequence of actions in advance**; the spread
  of what the robot believes at the end of the previous action is kept.
- The Kalman gains start from the covariance of the estimation error,
  `Cov(true - estimate) = [I, -I] R0 [I, -I]'`.
- The plan must start at (or near) the initial mean: the method linearises around the plan
  (a warning is printed otherwise).

For the arm episode, the starting Gaussian is built as:

- base block: from the drive's end outcome (the true and estimated base pose);
- joint block: small, from the encoders;
- covariance between base and joints: zero (independent).

Observed effect (not a bug): a larger initial covariance does not always increase the
collision probability. It also raises the Kalman gains for a while, which can leave the robot
better localised later. On carPath1, 4 x P0 gives 0.6797 instead of 0.6851, and a Monte Carlo
simulation of the same linear model agrees (0.7090 instead of 0.7132).

## 4. Collision geometry through forward kinematics

The obstacles live in 3D space and the arm hits them with its links, so the joint vector cannot
be tested against the map directly.

1. Cover each link with a few spheres (centres along the link, radius covering it).
2. Each sphere centre `c_i = FK_i(base pose, q)` (forward kinematics).
3. Linearise around the nominal configuration of each stage:
   `c_i ~ FK_i(x*) + J_i (x - x*)`, with `J_i` the kinematic Jacobian (3 x state dimension,
   including the base pose columns, so the base uncertainty reaches every sphere).
4. Each sphere centre is then Gaussian: `N(FK_i(x*) + J_i y, J_i R J_i')`.
5. Compute the moments of that 3D Gaussian inside each (inflated) obstacle, then extend them to
   the full state exactly with `lift(mean, S, T, mean_z, cov_z)` and `T = J_i`. `lift` already
   accepts any linear map, so this is the same trick as for the 2D position today.

Linearisation caveat: forward kinematics is strongly nonlinear. With joint uncertainty of a few
degrees on a long arm, the linear approximation of the far links degrades. Encoders are usually
accurate enough, but check it with a Monte Carlo simulation of the arm.

## 5. 3D obstacle primitives

| Primitive | Collision moments in 3D | Status of the math |
|---|---|---|
| Half-space `a'p >= b` | 1D truncated normal along `a` (`tail_moments`), same as 2D | ready: works in any dimension |
| Ellipsoid | Ruben series + Arismendi & Broda (2017) Prop. 1.1, written for n dimensions | small generalisation of `ellipse_moments` (n = 3: eigen-decomposition and coefficient recursion already n-generic in the paper) |
| Box (oriented) | probability: trivariate normal cdf (Genz has an algorithm, Genz & Bretz 2009); moments: Manjunath & Wilhelm (2012) formulas for general n (or Kan & Robotti 2017) | largest piece of new math |
| Wedge / overlaps | intersections of half-spaces = boxes with infinite sides in transformed coordinates | same box code |

Query and skipping (as today): Mahalanobis distance from each sphere's mean to each obstacle,
skip beyond 5 sigma; prefilter with bounding spheres.

## 6. Meshes: approximation and inflation

The moment formulas are exact only for simple shapes, so each environment mesh is approximated:

1. Convex decomposition of the mesh (tools such as V-HACD or CoACD).
2. Each convex piece approximated by an oriented bounding box or an ellipsoid (e.g. a
   minimum-volume enclosing ellipsoid).
3. Inflation by the arm sphere radius `r` (Minkowski sum with a ball):
   - box: enlarge every half-size by `r` (contains the exact rounded box: conservative);
   - ellipsoid: enlarge every semi-axis by `r` (contains the exact inflated shape:
     conservative).
4. The pieces of one mesh touch or overlap, which approach A (subtracting) cannot handle.
   Since the arm uses approach B anyway (section 7), overlapping pieces are handled the same
   way.

## 7. Several spheres: how to combine (approach B)

Today each obstacle defines one collision region in state space and the regions are disjoint,
so approach A (subtract the collision parts) is exact. With several spheres, "sphere 1 in the
box" and "sphere 2 in the box" are **overlapping** regions in joint space (the arm can hit with
two links at the same stage). Options:

- **Approach B (recommended for the arm)**: truncate sphere by sphere (and obstacle by obstacle),
  closest first (by Mahalanobis distance or collision probability), re-approximating the free
  part as a Gaussian after each one. Handles overlaps; depends on the order and adds one
  approximation per truncation.
- Exact inclusion-exclusion over pairs of spheres: each pair is a 6D truncation, costly.
- Only the closest sphere per obstacle: fast but underestimates the probability.

Reference on why sequential truncation depends on the order and how expectation propagation
fixes it: Cunningham, Hennig, Lacoste-Julien, "Gaussian probabilities and expectation
propagation", arXiv:1111.6832.

## 8. The arm while driving

During `drive` actions the stowed arm is part of the base's outline: include it in the base
footprint (a few circles, the same mechanism as the arm spheres in 2D) or in the inflation of
the 2D obstacles. The current 2D script treats the robot as a point; inflating the obstacles by
the base radius (stowed arm included) is the simplest fix.

## 9. Code structure

Rather than copying `lqgmp_obstacles.py`, move the shared core into a module:

- core (shared): `preprocess` (LQR + Kalman), propagation, outcome accumulation (raw moments,
  collision time), `lift`, moment matching, `initial_distribution`, robot model loading;
- front end 2D (current): `ObstacleMap` 2D, half-planes / boxes / ellipses, approach A,
  heatmap;
- front end 3D (new): forward kinematics and sphere model, 3D primitives, mesh import and
  inflation, approach B.

Fixes and improvements to the core then reach both.

## 10. Implementation order

1. ~~Initial distribution `(mean, cov)` in the current script~~ (done).
2. Factor out the shared core.
3. Robot model interface for the arm: state layout, FK and sphere Jacobians
   (`spheres(x) -> centres, radii`, `sphere_jacobians(x) -> J_i`).
4. Start with a **planar arm** (2-3 joints, 2D links) in the current 2D map: it exercises the
   FK lifting and the multi-sphere combination (approach B) without any 3D math.
5. 3D half-spaces and ellipsoids.
6. 3D boxes (trivariate cdf and moments).
7. Mesh import, convex decomposition, fitting and inflation.
8. Chain with the driving script through `--save-end` / `--init`.

Rough effort:

| Piece | Effort |
|---|---|
| Starting distribution from the previous action | done |
| 3D half-spaces and ellipsoids | small to medium |
| Base footprint as circles or inflated obstacles | small |
| Robot points through forward kinematics (spheres, Jacobians, lifting through J) | medium |
| Sequential combination of spheres (approach B) | medium |
| 3D boxes (trivariate cdf and moments) | medium to large |
| Arm and mobile-manipulator model files | medium (depends on the robot) |

## 11. Validation (as done for the 2D code)

- Every moment routine against numerical integration (3D: `scipy.integrate.tplquad` or Monte
  Carlo with millions of samples) and against closed forms where they exist (e.g. a half-space
  as an ellipsoid or box limit).
- Moment conservation per stage: collision parts + free part = the original Gaussian.
- The whole episode against a Monte Carlo simulation of the same linear model (and of the
  nonlinear FK) with collisions checked at the stages.
- Known limitation to keep in mind: the free part is replaced by a Gaussian after each
  truncation; the tails it puts back into the obstacles are counted again at later stages (on
  carPath6 this adds about 0.05 to the collision probability compared with Monte Carlo).
  The fix would be a mixture of Gaussians.
