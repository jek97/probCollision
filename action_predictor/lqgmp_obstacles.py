#!/usr/bin/env python3
"""
Collision outcomes of a nominal plan against a map of half planes, boxes and ellipses.

Derived from lqgmp_truncate_fixed.py (Patil, van den Berg, Alterovitz, ICRA 2012, with the
fixes #2-#4 of KNOWN_ISSUES.md). The robot is followed with LQR feedback and a Kalman filter,
and the joint Gaussian of (true state, estimate) is propagated along the plan, as in the
paper. What changes is the map and the way each stage is truncated:

* The robot (motion model, sensor model, noise, controller weights, default plan) is read
  from a separate file, e.g. robot_dynamic_model/car2d.py (the paper's car, default) or
  robot_dynamic_model/diffdrive_battery.py. See "ROBOT MODEL INTERFACE" below.
* The map is a list of obstacle primitives (ObstacleMap):
      half planes  {p : a'p >= b}          the boundary of the (bounded) environment
      boxes        rotated rectangles      obstacles inside the environment
      ellipses     rotated ellipses        obstacles inside the environment
  plus optional sensor zones (e.g. degraded GPS) used by the robot's sensor model.
* At every stage, for every obstacle within MAHAL_CUTOFF standard deviations, the moments of
  the part of the Gaussian that lies INSIDE the obstacle (the collision part) are computed
  exactly, with a method that depends on the shape:
      half plane  closed form (1D truncated normal along the normal)
      box         bivariate normal cdf (Owen's T, see bvn_cdf) and the truncated moments of
                  Manjunath & Wilhelm (2012) / Kan & Robotti (2017)
      ellipse     Ruben (1962) series and Arismendi & Broda (2017), Prop. 1.1
  The robot model can also declare obstacles in state space (STATE_CONSTRAINTS, half spaces
  a'x >= b of the true state, e.g. "battery empty": batt <= batt_min); their overlap with the
  position obstacles is subtracted exactly (see overlap_moments).
* Collisions are absorbing: the collision part of each obstacle is stored as an outcome,
  and only the collision-free part is propagated to the next stage.

Result: a set of outcomes, each with a probability (zeroth moment), a mean (first) and a
covariance (second) of the state [true state; estimate] at the time of collision, plus the
expected time of collision. One outcome per obstacle (and per state constraint), and one for
reaching the end of the plan without collision. The probabilities add up to 1.

HOW SEVERAL OBSTACLES ARE COMBINED IN ONE STAGE ("approach A")
------------------------------------------------------------
The obstacles are disjoint (the map is checked for it, except for half planes, see below),
so the collision regions of one stage do not overlap and the integrals simply add up:
    free mass   = 1           - sum_j mass_j
    free mean   = (mu         - sum_j mass_j * mean_j) / free mass          (raw moments)
    free 2nd m. = (S + mu mu' - sum_j mass_j * (cov_j + mean_j mean_j')) / free mass
This is exact; the only approximation is that the free part, which is not Gaussian, is then
replaced by the Gaussian with the same mean and covariance (moment matching) once per stage.
The result does not depend on the order of the obstacles.
Overlaps are removed by inclusion-exclusion, each assigned to one outcome so that the
outcomes stay disjoint:
  * Half planes of the boundary overlap each other beyond the corners of the environment
    (e.g. x > 9.5 and y > 9.5). That overlap, a wedge, is a box with two infinite sides in
    the coordinates (a1'p, a2'p): computed with the box formula and subtracted once, from the
    farther of the two walls. Overlaps of three or more half planes are not corrected (they
    do not exist for a rectangular environment, and are far outside the corners of a convex
    polygon).
  * A state constraint (battery empty) overlaps every position obstacle in the joint space.
    Its outcome is: constraint - sum_j (constraint and obstacle j) + sum_wedges (constraint
    and wedge), i.e. "battery empty while in free space"; the overlap stays with the
    collision outcome. Several state constraints are assumed disjoint from each other.
For comparison, "approach B" truncates against one obstacle at a time and re-approximates
the free part as a Gaussian after each one; it handles overlapping obstacles but depends on
the order and adds one approximation per obstacle.
Further reading:
  - Truncating a Kalman filter Gaussian against constraints and keeping the mean and
    covariance of the truncated density: D. Simon, D. L. Simon, "Constrained Kalman filtering
    via density function truncation for turbofan engine health estimation", Int. J. Systems
    Science 41(2):159-171, 2010.
  - Why moment matching of Gaussian truncations depends on the order in which constraints are
    applied, and how expectation propagation fixes it: J. P. Cunningham, P. Hennig,
    S. Lacoste-Julien, "Gaussian probabilities and expectation propagation", arXiv:1111.6832.
  - Probability of hitting one of several obstacles as a sum over obstacles (Boole's bound,
    which is an equality for disjoint regions): L. Blackmore, M. Ono, B. C. Williams,
    "Chance-constrained optimal path planning with obstacles", IEEE T-RO 27(6):1080-1094, 2011.

LIMITATION: THE FREE PART IS NOT GAUSSIAN
-----------------------------------------
After removing a box or an ellipse from the Gaussian, the free part can be far from Gaussian.
When the distribution passes on both sides of an obstacle, the free part has two lobes, and
the single Gaussian that replaces it can have its mean INSIDE the obstacle, with an inflated
covariance. Even with a single wall, the free part has a sharp edge and the Gaussian that
replaces it puts tails back into the obstacle, which are counted again at the next stages
(on carPath6 this adds about 0.05 to the collision probability, measured against a Monte
Carlo simulation of the same linear model). The paper (and lqgmp_truncate.py) has the same
issue. A natural extension is to split the free part into a mixture of Gaussians (one per
lobe) and propagate each component; it is not done here.

ROBOT MODEL INTERFACE
---------------------
A robot model is a Python file (see robot_dynamic_model/) that defines:
    NAME                      short description
    SDIM, XDIM, UDIM, MDIM, ZDIM
                              dimensions: position (the FIRST SDIM state entries, checked
                              against the map), state, control, motion noise, measurement
    STATE_NAMES               names of the XDIM state entries
    DT_DEFAULT                time step
    P0 (XDIM x XDIM)          covariance of the initial state estimate error
    M_NOISE (MDIM x MDIM)     motion noise covariance, m ~ N(0, M)
    C_COST, D_COST            LQR weights on state and control deviations
    f(x, u, m, dt)            motion model x_{k+1} = f(x_k, u_k, m_k)
    dfdx, dfdu, dfdm (x, u, dt)   its Jacobians: XDIM x XDIM, XDIM x UDIM, XDIM x MDIM
    h(x, n)                   sensor model z_k = h(x_k, n_k)
    dhdx(x), dhdn(x)          its Jacobians: ZDIM x XDIM, ZDIM x ZDIM
    meas_noise_cov(x, omap)   sensor noise covariance N at state x (may depend on the map's
                              sensor zones, e.g. degraded GPS)
    STATE_CONSTRAINTS         list of {"name", "a" (XDIM), "b"}: obstacles a'x >= b on the
                              true state (e.g. battery empty); [] if none
    default_plan()            (path_x, path_u, dt, name): a plan with x[k+1] = f(x[k], u[k], 0)
    default_map() (optional)  ObstacleMap to use when --map is not given
The estimator only uses the Jacobians along the nominal plan; f and h are for generating or
simulating plans.

Usage:
    python3 lqgmp_obstacles.py                                     # car, carPath1, car map
    python3 lqgmp_obstacles.py --path ../ProbCollision/LQGMP/carPath6.txt --dt 0.3
    python3 lqgmp_obstacles.py --robot robot_dynamic_model/diffdrive_battery.py
    python3 lqgmp_obstacles.py --map maps/car_map.json             # map from file
    python3 lqgmp_obstacles.py --save-map maps/car_map.json        # write the map in use
    python3 lqgmp_obstacles.py --heatmap out/heat.png              # debug heatmap (0.1 m cells)
    python3 lqgmp_obstacles.py --init start.json                   # noisy start (mean, cov)
    python3 lqgmp_obstacles.py --save-end end.json                 # end outcome, for the next --init
"""

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import erfcx, owens_t
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROBOT = os.path.join(HERE, "robot_dynamic_model", "car2d.py")

# Obstacles farther than MAHAL_CUTOFF standard deviations (Mahalanobis distance from the mean
# to the closest point of the obstacle) are skipped at that stage. 5 sigma means a collision
# probability below about 3e-7 per obstacle and stage. (The original code uses the same idea
# with 3 sigma in its convex-region query.)
MAHAL_CUTOFF = 5.0

SDIM = 2  # the map is 2D: the first two state entries of every robot are its position


def load_model(filename):
    """Load a robot model file (see ROBOT MODEL INTERFACE) as a module."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)  # so that a model can import lqgmp_obstacles (default_map)
    name = "robot_model_" + os.path.splitext(os.path.basename(filename))[0]
    spec = importlib.util.spec_from_file_location(name, filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.SDIM != SDIM:
        raise ValueError("the map is 2D: the robot model must have SDIM = 2")
    return mod


# =============================================================================
# 1D and 2D Gaussian helpers

SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)


def norm_pdf(x):
    if math.isinf(x):
        return 0.0
    return math.exp(-0.5 * x * x) / SQRT2PI


def norm_cdf(x):
    return 0.5 * math.erfc(-x / SQRT2)


def bvn_cdf(h, k, rho):
    """
    P(X <= h, Y <= k) for a standard bivariate normal with correlation rho.

    Uses Owen's T function (one of the bivariate methods in Genz & Bretz, 2009, Sec. 2.1):
        Phi2(h, k; rho) = Phi(h)/2 + Phi(k)/2 - T(h, a_h) - T(k, a_k) - beta
    with a_h = (k - rho h) / (h sqrt(1 - rho^2)), a_k = (h - rho k) / (k sqrt(1 - rho^2)),
    beta = 0 if h k > 0 or (h k = 0 and h + k >= 0), 1/2 otherwise. scipy's owens_t is
    accurate to machine precision, so this is exact for our purposes (and deterministic,
    unlike the randomised quasi-Monte Carlo used for higher dimensions).
    """
    if h == -math.inf or k == -math.inf:
        return 0.0
    if h == math.inf:
        return norm_cdf(k)
    if k == math.inf:
        return norm_cdf(h)
    if rho > 1.0 - 1e-12:
        return norm_cdf(min(h, k))
    if rho < -1.0 + 1e-12:
        return max(0.0, norm_cdf(h) + norm_cdf(k) - 1.0)
    # the formula divides by h and k: move exact zeros by a negligible amount
    if h == 0.0:
        h = 1e-15
    if k == 0.0:
        k = 1e-15
    s = math.sqrt(1.0 - rho * rho)
    beta = 0.0 if h * k > 0 else 0.5
    return (0.5 * norm_cdf(h) + 0.5 * norm_cdf(k)
            - owens_t(h, (k - rho * h) / (h * s)) - owens_t(k, (h - rho * k) / (k * s)) - beta)


# =============================================================================
# Moments of a Gaussian inside each obstacle primitive.
# Every function takes the 2D position Gaussian N(mu, S) and returns (mass, mean, cov) of
# the part inside the obstacle: mass = P(p in O), mean = E[p | p in O], cov = Cov[p | p in O].


def tail_moments(m, v, b):
    """Mass, mean and variance of the upper tail y >= b of y ~ N(m, v)."""
    s = math.sqrt(v)
    alpha = (b - m) / s
    mass = 0.5 * math.erfc(alpha / SQRT2)  # P(y >= b)
    lam = math.sqrt(2.0 / math.pi) / erfcx(alpha / SQRT2)  # phi(alpha) / (1 - Phi(alpha)), stable
    return mass, m + s * lam, v * (1.0 + alpha * lam - lam * lam)


def halfplane_moments(mu, S, a, b):
    """
    Obstacle {p : a'p >= b} (a = unit normal pointing into the obstacle).

    y = a'p is N(m, v); its upper tail y >= b has the classic truncated-normal moments.
    The 1D result is extended to 2D with the conditioning (lifting) formula, as in the paper.
    """
    m = float(a @ mu)
    v = float(a @ S @ a)
    mass, y_mean, y_var = tail_moments(m, v, b)
    g = (S @ a) / v  # regression of p on y
    return mass, mu + g * (y_mean - m), S + np.outer(g, g) * (y_var - v)


def rect_moments(m, S, lo, hi):
    """
    2D normal N(m, S) restricted to the rectangle lo <= x <= hi (bounds may be +-inf).

    Zeroth moment: bivariate normal cdf at the four corners (bvn_cdf).
    First and second moments: the Tallis / Manjunath & Wilhelm (2012) formulas, written out
    for n = 2 (Kan & Robotti, 2017, give the same moments by recursion). With z = x - m,
    a = lo - m, b = hi - m and F_k(x) = density of z_k at x times P(other coordinate in
    range | z_k = x):
        E[z 1]      = S c,                     c_k = F_k(a_k) - F_k(b_k)
        E[z_i z_j 1] = S_ij P + sum_k S_ik (G_kj(a_k) - G_kj(b_k))
    with G_kk(x) = x F_k(x) and, for j != k, G_kj(x) = phi_k(x) * integral of z_j times the
    conditional density of z_j given z_k = x over [a_j, b_j].
    """
    a = np.asarray(lo, dtype=float) - m
    b = np.asarray(hi, dtype=float) - m
    sd = np.sqrt(np.diag(S))
    rho = S[0, 1] / (sd[0] * sd[1])

    P = (bvn_cdf(b[0] / sd[0], b[1] / sd[1], rho) - bvn_cdf(a[0] / sd[0], b[1] / sd[1], rho)
         - bvn_cdf(b[0] / sd[0], a[1] / sd[1], rho) + bvn_cdf(a[0] / sd[0], a[1] / sd[1], rho))
    if P <= 0.0:
        return 0.0, m.copy(), S.copy()

    def terms(k, x):
        """(F_k(x), G_kk(x), G_kq(x)) for coordinate k at value x; q is the other one."""
        if math.isinf(x):
            return 0.0, 0.0, 0.0
        q = 1 - k
        dens = norm_pdf(x / sd[k]) / sd[k]
        cm = S[q, k] / S[k, k] * x  # conditional mean of z_q given z_k = x
        cs = math.sqrt(max(S[q, q] - S[q, k] ** 2 / S[k, k], 0.0))  # conditional std
        al = (a[q] - cm) / cs
        be = (b[q] - cm) / cs
        pr = norm_cdf(be) - norm_cdf(al)
        Fk = dens * pr
        Gkq = dens * (cm * pr + cs * (norm_pdf(al) - norm_pdf(be)))
        return Fk, x * Fk, Gkq

    ta = [terms(0, a[0]), terms(1, a[1])]
    tb = [terms(0, b[0]), terms(1, b[1])]
    c = np.array([ta[0][0] - tb[0][0], ta[1][0] - tb[1][0]])
    Ez = S @ c

    # D[k, j] = G_kj(a_k) - G_kj(b_k)
    D = np.zeros((2, 2))
    for k in range(2):
        q = 1 - k
        D[k, k] = ta[k][1] - tb[k][1]
        D[k, q] = ta[k][2] - tb[k][2]
    Ezz = S * P + S @ D
    Ezz = 0.5 * (Ezz + Ezz.T)

    mean_z = Ez / P
    cov = Ezz / P - np.outer(mean_z, mean_z)
    return P, m + mean_z, cov


def box_moments(mu, S, center, R, half):
    """Rotated box {p : -half <= R'(p - center) <= half}: rect_moments in the box frame."""
    ms = R.T @ (mu - center)
    Ss = R.T @ S @ R
    P, mean_s, cov_s = rect_moments(ms, Ss, -half, half)
    return P, center + R @ mean_s, R @ cov_s @ R.T


def wedge_moments(mu, S, a1, b1, a2, b2):
    """Intersection of two half planes {a1'p >= b1, a2'p >= b2}: a box with two infinite sides
    in the coordinates s = (a1'p, a2'p)."""
    T = np.vstack([a1, a2])
    Ti = np.linalg.inv(T)
    P, mean_s, cov_s = rect_moments(T @ mu, T @ S @ T.T, [b1, b2], [math.inf, math.inf])
    return P, Ti @ mean_s, Ti @ cov_s @ Ti.T


RUBEN_MAX_TERMS = 20000


def ellipse_moments(mu, S, center, Amat):
    """
    Ellipse {p : (p - c)' A (p - c) <= 1}: Arismendi & Broda (2017), Prop. 1.1, with the
    Ruben (1962) series.

    Notation of the paper: S = P P' (Cholesky), K and E = diag(e) the eigenvectors and
    eigenvalues of P' A P, b(t) = K' P^-1 (c - mu - S t). Then
        P(Q <= 1) = sum_i c_i F_{n+2i}(1/p)              (F = central chi-square cdf)
    with p = 29/32 min(e) and the coefficients (paper eqs. 6-8)
        c_0 = exp(-b'b/2) prod_j (p/e_j)^(1/2),   c_i = (2i)^-1 sum_{k<i} d_{i-k} c_k,
        d_i = sum_j (1 - p/e_j)^i + i p sum_j b_j^2/e_j (1 - p/e_j)^(i-1).
    The paper writes the moments of the truncated MGF through the derivatives of c_i with
    respect to t (its eqs. 3-4); b is linear in t, so they follow from the derivatives with
    respect to b (computed here alongside c_i, forward mode) and db/dt = -K' P'.
    The paper truncates to the OUTSIDE {a <= Q}, using G = 1 - F; the collision part here is
    the INSIDE, so F is used instead.
    """
    n = 2
    Pc = np.linalg.cholesky(S)
    e, K = np.linalg.eigh(Pc.T @ Amat @ Pc)
    bvec = K.T @ np.linalg.solve(Pc, center - mu)
    p = 29.0 / 32.0 * e.min()
    g = 1.0 - p / e  # in [0, 1)
    x = 1.0 / p  # argument of the chi-square cdfs (a/p with a = 1)

    # c_i, dc_i/db (2) and d2c_i/db2 (2x2), stored in arrays (index i), with a running scale
    # (log_scale) to avoid the underflow of c_0 = exp(-b'b/2)... when b is large
    log_scale = -0.5 * float(bvec @ bvec) + 0.5 * float(np.sum(np.log(p / e)))
    cap = 256
    c = np.zeros(cap)
    dc = np.zeros((cap, n))
    d2c = np.zeros((cap, n, n))
    dv = np.zeros(cap)  # d_i (index 0 unused)
    ddv = np.zeros((cap, n))  # d d_i / db
    d2dv = np.zeros((cap, n))  # d2 d_i / db2 (diagonal)
    c[0], dc[0], d2c[0] = 1.0, -bvec, np.outer(bvec, bvec) - np.eye(n)
    b2e = bvec ** 2 / e

    total_w = math.exp(log_scale)  # running sum of the c_i (true scale): tends to 1
    i = 0
    while True:
        i += 1
        if i >= RUBEN_MAX_TERMS:
            raise RuntimeError("Ruben series did not converge (ellipse much larger than sigma "
                               "or very elongated in the whitened space)")
        if i >= cap:  # grow the arrays
            c, dc, d2c, dv, ddv, d2dv = (np.concatenate([arr, np.zeros_like(arr)])
                                         for arr in (c, dc, d2c, dv, ddv, d2dv))
            cap *= 2
        gi1 = g ** (i - 1)
        dv[i] = float(np.sum(g ** i) + i * p * np.sum(b2e * gi1))
        ddv[i] = 2.0 * i * p * bvec / e * gi1
        d2dv[i] = 2.0 * i * p / e * gi1
        # c_i = (2i)^-1 sum_{k<i} d_{i-k} c_k, and its derivatives (product rule)
        dr, ddr, d2dr = dv[i:0:-1], ddv[i:0:-1], d2dv[i:0:-1]  # d_{i-k} for k = 0 .. i-1
        ck, dck, d2ck = c[:i], dc[:i], d2c[:i]
        cross = ddr.T @ dck  # sum_k dd_{i-k} dc_k'
        c[i] = (dr @ ck) / (2 * i)
        dc[i] = (ddr.T @ ck + dr @ dck) / (2 * i)
        d2c[i] = (np.diag(d2dr.T @ ck) + cross + cross.T + np.einsum("k,kjl->jl", dr, d2ck)) / (2 * i)

        if abs(c[i]) > 1e200:  # rescale (log_scale keeps track of the factor)
            c[:i + 1] *= 1e-200
            dc[:i + 1] *= 1e-200
            d2c[:i + 1] *= 1e-200
            log_scale += math.log(1e200)

        if log_scale > -745:
            total_w += c[i] * math.exp(log_scale)
        # stop when the remaining weight of the mixture (1 - sum c_i) times the largest
        # remaining cdf F_{n+2i}(x) is negligible
        if i >= 2:
            Fi_now = chi2.cdf(x, n + 2 * i)
            if Fi_now < 1e-300 or (total_w > 1.0 - 1e-6 and max(1.0 - total_w, 0.0) * Fi_now < 1e-15):
                break

    m = i + 1
    Fi = chi2.cdf(x, n + 2 * np.arange(m))
    scale = math.exp(log_scale) if log_scale > -745 else 0.0
    H = scale * float(Fi @ c[:m])
    dH = scale * (Fi @ dc[:m])
    d2H = scale * np.einsum("i,ijk->jk", Fi, d2c[:m])
    if H <= 0.0:
        return 0.0, mu.copy(), S.copy()

    J = -K.T @ Pc.T  # db/dt
    delta = J.T @ dH / H  # E[p | inside] - mu
    cov = S + J.T @ d2H @ J / H - np.outer(delta, delta)
    return H, mu + delta, 0.5 * (cov + cov.T)


# =============================================================================
# Map: obstacle primitives
#
# A map is a set of disjoint obstacles in the plane:
#   halfplanes  {p : a'p >= b}, a = unit normal pointing INTO the obstacle (out of free
#               space). Used for the boundary of the environment, which is always bounded.
#   boxes       center c, size (width, height) along the box axes, rotation angle (rad):
#               {p : |R(angle)'(p - c)| <= size/2 componentwise}
#   ellipses    center c, semi-axes (r1, r2), rotation angle (rad):
#               {p : (p - c)' A (p - c) <= 1}, A = R diag(1/r1^2, 1/r2^2) R'
# Rules (checked by ObstacleMap.validate): boxes and ellipses lie inside all half planes
# and do not overlap each other (touching is allowed); two half planes are not parallel with
# the same orientation. Half planes may overlap each other beyond the corners (corrected
# exactly, see wedge_moments).
#
# Sensor zones (optional, not obstacles): rotated boxes with properties read by the robot's
# sensor model, e.g. {"name": "bridge", "center": [x, y], "size": [w, h], "angle": rad,
# "gps_sigma": 1.0, "transition": 1.0}. zone_weights(p) gives, for each zone, a weight that
# is 1 inside, decreases linearly to 0 over "transition" metres outside, and 0 beyond.
#
# Storage: a JSON file, readable and easy to edit by hand:
#   {"halfplanes": [{"name": ..., "a": [ax, ay], "b": b}, ...],
#    "boxes":      [{"name": ..., "center": [x, y], "size": [w, h], "angle": rad}, ...],
#    "ellipses":   [{"name": ..., "center": [x, y], "semi_axes": [r1, r2], "angle": rad}, ...],
#    "sensor_zones": [{"name": ..., "center": [x, y], "size": [w, h], "angle": rad, ...}, ...]}
# In memory, each primitive type is kept as numpy arrays, so the query is vectorised over all
# obstacles of a type. Loading is negligible compared with the estimation; for maps with very
# many obstacles a binary format (np.savez) and a spatial grid would be the next step.


def rot(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


class ObstacleMap:
    def __init__(self, halfplanes=(), boxes=(), ellipses=(), zones=()):
        self.hp_name = [h.get("name", f"halfplane_{i}") for i, h in enumerate(halfplanes)]
        a = np.array([h["a"] for h in halfplanes], dtype=float).reshape(-1, 2)
        nrm = np.linalg.norm(a, axis=1) if len(a) else np.zeros(0)
        self.hp_a = a / nrm[:, None] if len(a) else a
        self.hp_b = (np.array([h["b"] for h in halfplanes], dtype=float) / nrm) if len(a) else np.zeros(0)

        self.box_name = [o.get("name", f"box_{i}") for i, o in enumerate(boxes)]
        self.box_c = np.array([o["center"] for o in boxes], dtype=float).reshape(-1, 2)
        self.box_half = 0.5 * np.array([o["size"] for o in boxes], dtype=float).reshape(-1, 2)
        self.box_angle = np.array([o.get("angle", 0.0) for o in boxes], dtype=float)
        self.box_R = np.array([rot(t) for t in self.box_angle]).reshape(-1, 2, 2)
        self.box_radius = np.linalg.norm(self.box_half, axis=1)  # bounding circle

        self.el_name = [o.get("name", f"ellipse_{i}") for i, o in enumerate(ellipses)]
        self.el_c = np.array([o["center"] for o in ellipses], dtype=float).reshape(-1, 2)
        self.el_r = np.array([o["semi_axes"] for o in ellipses], dtype=float).reshape(-1, 2)
        self.el_angle = np.array([o.get("angle", 0.0) for o in ellipses], dtype=float)
        self.el_R = np.array([rot(t) for t in self.el_angle]).reshape(-1, 2, 2)
        self.el_A = np.array([R @ np.diag(1.0 / r ** 2) @ R.T
                              for R, r in zip(self.el_R, self.el_r)]).reshape(-1, 2, 2)
        self.el_radius = self.el_r.max(axis=1) if len(self.el_r) else np.zeros(0)

        self.zones = [dict(z) for z in zones]
        self._zone_R = [rot(z.get("angle", 0.0)) for z in self.zones]

        # global obstacle ids: half planes, then boxes, then ellipses
        self.names = self.hp_name + self.box_name + self.el_name
        self.n_hp, self.n_box, self.n_el = len(self.hp_b), len(self.box_c), len(self.el_c)

    def kind(self, gid):
        if gid < self.n_hp:
            return "halfplane", gid
        if gid < self.n_hp + self.n_box:
            return "box", gid - self.n_hp
        return "ellipse", gid - self.n_hp - self.n_box

    # --- storage -------------------------------------------------------------------------

    def to_dict(self):
        return {
            "halfplanes": [{"name": n, "a": a.tolist(), "b": float(b)}
                           for n, a, b in zip(self.hp_name, self.hp_a, self.hp_b)],
            "boxes": [{"name": n, "center": c.tolist(), "size": (2 * h).tolist(), "angle": float(t)}
                      for n, c, h, t in zip(self.box_name, self.box_c, self.box_half, self.box_angle)],
            "ellipses": [{"name": n, "center": c.tolist(), "semi_axes": r.tolist(), "angle": float(t)}
                         for n, c, r, t in zip(self.el_name, self.el_c, self.el_r, self.el_angle)],
            "sensor_zones": self.zones,
        }

    def save(self, filename):
        with open(filename, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, filename):
        with open(filename) as fh:
            d = json.load(fh)
        m = cls(d.get("halfplanes", []), d.get("boxes", []), d.get("ellipses", []), d.get("sensor_zones", []))
        m.validate()
        return m

    # --- validation ----------------------------------------------------------------------

    def _box_corners(self, i):
        h = self.box_half[i]
        loc = np.array([[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]]])
        return self.box_c[i] + loc @ self.box_R[i].T

    def validate(self, tol=1e-9):
        """Raise ValueError if the map breaks the rules listed above."""
        # half planes: no two with the same orientation, opposite ones must not overlap
        for i in range(self.n_hp):
            for j in range(i + 1, self.n_hp):
                dot = float(self.hp_a[i] @ self.hp_a[j])
                if dot > 1.0 - 1e-12:
                    raise ValueError(f"half planes {self.hp_name[i]} and {self.hp_name[j]} are parallel")
                if dot < -1.0 + 1e-12 and self.hp_b[i] + self.hp_b[j] < -tol:
                    raise ValueError(f"opposite half planes {self.hp_name[i]} and {self.hp_name[j]} overlap")
        # boxes and ellipses inside every half plane
        for i in range(self.n_box):
            for j in range(self.n_hp):
                if np.max(self._box_corners(i) @ self.hp_a[j]) > self.hp_b[j] + tol:
                    raise ValueError(f"box {self.box_name[i]} crosses half plane {self.hp_name[j]}")
        for i in range(self.n_el):
            Ainv = np.linalg.inv(self.el_A[i])
            for j in range(self.n_hp):
                a = self.hp_a[j]
                if a @ self.el_c[i] + math.sqrt(a @ Ainv @ a) > self.hp_b[j] + tol:
                    raise ValueError(f"ellipse {self.el_name[i]} crosses half plane {self.hp_name[j]}")
        # boxes pairwise disjoint (separating axis test)
        for i in range(self.n_box):
            for j in range(i + 1, self.n_box):
                ci, cj = self._box_corners(i), self._box_corners(j)
                axes = list(self.box_R[i].T) + list(self.box_R[j].T)
                if not any(np.max(ci @ ax) <= np.min(cj @ ax) + tol or np.max(cj @ ax) <= np.min(ci @ ax) + tol
                           for ax in axes):
                    raise ValueError(f"boxes {self.box_name[i]} and {self.box_name[j]} overlap")
        # ellipse vs box: the minimum of the ellipse's quadratic over the box must be >= 1
        for i in range(self.n_el):
            for j in range(self.n_box):
                q, _ = _box_min_quadratic(self.el_c[i], self.el_A[i], self.box_c[j], self.box_R[j], self.box_half[j])
                if q < 1.0 - tol:
                    raise ValueError(f"ellipse {self.el_name[i]} overlaps box {self.box_name[j]}")
        # ellipse vs ellipse: checked on a dense sample of the boundary (approximate)
        th = np.linspace(0.0, 2.0 * math.pi, 721)
        circ = np.stack([np.cos(th), np.sin(th)], axis=1)
        for i in range(self.n_el):
            bi = self.el_c[i] + (circ * self.el_r[i]) @ self.el_R[i].T
            for j in range(i + 1, self.n_el):
                bj = self.el_c[j] + (circ * self.el_r[j]) @ self.el_R[j].T
                qi = np.einsum("ni,ij,nj->n", bj - self.el_c[i], self.el_A[i], bj - self.el_c[i])
                qj = np.einsum("ni,ij,nj->n", bi - self.el_c[j], self.el_A[j], bi - self.el_c[j])
                if qi.min() < 1.0 - 1e-6 or qj.min() < 1.0 - 1e-6:
                    raise ValueError(f"ellipses {self.el_name[i]} and {self.el_name[j]} overlap")

    # --- query ---------------------------------------------------------------------------

    def query(self, mu, S, cutoff=MAHAL_CUTOFF):
        """
        Obstacles that come within `cutoff` standard deviations of N(mu, S).

        Returns a list of (distance, global id, closest point), sorted by distance, where
        distance is the Mahalanobis distance from mu to the closest point of the obstacle
        (0 if mu is inside it) and closest point is that point (mu if inside).
        A cheap Euclidean test against bounding circles discards most boxes and ellipses
        first: the Mahalanobis distance is at least the Euclidean one / sqrt(lambda_max(S)).
        """
        out = []
        Si = np.linalg.inv(S)
        sig_max = math.sqrt(np.linalg.eigvalsh(S)[-1])

        if self.n_hp:
            v = np.einsum("ni,ij,nj->n", self.hp_a, S, self.hp_a)
            gap = self.hp_b - self.hp_a @ mu
            dist = np.maximum(gap, 0.0) / np.sqrt(v)
            for i in np.nonzero(dist <= cutoff)[0]:
                cp = mu + (S @ self.hp_a[i]) * max(gap[i], 0.0) / v[i]
                out.append((float(dist[i]), int(i), cp))

        if self.n_box:
            eucl = np.linalg.norm(self.box_c - mu, axis=1) - self.box_radius
            for i in np.nonzero(eucl <= cutoff * sig_max)[0]:
                q, cp = _box_min_quadratic(mu, Si, self.box_c[i], self.box_R[i], self.box_half[i])
                dist = math.sqrt(max(q, 0.0))
                if dist <= cutoff:
                    out.append((dist, self.n_hp + int(i), cp))

        if self.n_el:
            eucl = np.linalg.norm(self.el_c - mu, axis=1) - self.el_radius
            for i in np.nonzero(eucl <= cutoff * sig_max)[0]:
                dist, cp = _ellipse_mahalanobis(mu, S, self.el_c[i], self.el_A[i])
                if dist <= cutoff:
                    out.append((dist, self.n_hp + self.n_box + int(i), cp))

        out.sort(key=lambda t: t[0])
        return out

    # --- sensor zones --------------------------------------------------------------------

    def zone_weights(self, p):
        """[(zone, weight)] for every sensor zone: 1 inside, linear down to 0 over the zone's
        "transition" distance (m) outside it."""
        out = []
        for z, R in zip(self.zones, self._zone_R):
            loc = R.T @ (np.asarray(p, dtype=float) - np.asarray(z["center"], dtype=float))
            d = float(np.linalg.norm(np.maximum(np.abs(loc) - 0.5 * np.asarray(z["size"]), 0.0)))
            tr = float(z.get("transition", 0.0))
            w = 1.0 if d == 0.0 else (max(0.0, 1.0 - d / tr) if tr > 0 else 0.0)
            out.append((z, w))
        return out

    # --- raster (for the debug heatmap) ---------------------------------------------------

    def bounds(self, margin=0.5):
        """Bounding box (xmin, xmax, ymin, ymax) of the environment enclosed by the half planes
        (vertices of their intersection), or of the obstacles if there are no half planes."""
        pts = []
        for i in range(self.n_hp):
            for j in range(i + 1, self.n_hp):
                T = np.vstack([self.hp_a[i], self.hp_a[j]])
                if abs(np.linalg.det(T)) < 1e-12:
                    continue
                q = np.linalg.solve(T, [self.hp_b[i], self.hp_b[j]])
                if np.all(self.hp_a @ q <= self.hp_b + 1e-9):
                    pts.append(q)
        if not pts:
            for k in range(self.n_box):
                pts.extend(self._box_corners(k))
            for k in range(self.n_el):
                pts.extend([self.el_c[k] - self.el_radius[k], self.el_c[k] + self.el_radius[k]])
        pts = np.array(pts)
        return (pts[:, 0].min() - margin, pts[:, 0].max() + margin,
                pts[:, 1].min() - margin, pts[:, 1].max() + margin)

    def rasterize(self, res, margin=0.5):
        """
        Grid of square cells of side `res` covering bounds(margin).

        Returns (x0, y0, xc, yc, label): x0, y0 the lower-left corner of the grid, xc, yc the
        cell centres (2D arrays, row = y, column = x) and label the global id of the obstacle
        containing each cell centre (-1 = free space).
        """
        xmin, xmax, ymin, ymax = self.bounds(margin)
        nx = int(math.ceil((xmax - xmin) / res))
        ny = int(math.ceil((ymax - ymin) / res))
        xc, yc = np.meshgrid(xmin + (np.arange(nx) + 0.5) * res, ymin + (np.arange(ny) + 0.5) * res)
        pts = np.stack([xc.ravel(), yc.ravel()], axis=1)
        label = np.full(len(pts), -1)
        for i in range(self.n_hp):
            label[(label < 0) & (pts @ self.hp_a[i] >= self.hp_b[i])] = i
        for i in range(self.n_box):
            loc = (pts - self.box_c[i]) @ self.box_R[i]
            label[(label < 0) & np.all(np.abs(loc) <= self.box_half[i], axis=1)] = self.n_hp + i
        for i in range(self.n_el):
            d = pts - self.el_c[i]
            inside = np.einsum("ni,ij,nj->n", d, self.el_A[i], d) <= 1.0
            label[(label < 0) & inside] = self.n_hp + self.n_box + i
        return xmin, ymin, xc, yc, label.reshape(xc.shape)

    def collision_moments(self, gid, mu, S):
        kind, i = self.kind(gid)
        if kind == "halfplane":
            return halfplane_moments(mu, S, self.hp_a[i], self.hp_b[i])
        if kind == "box":
            return box_moments(mu, S, self.box_c[i], self.box_R[i], self.box_half[i])
        return ellipse_moments(mu, S, self.el_c[i], self.el_A[i])


def _box_min_quadratic(x0, Qm, center, R, half):
    """min over the box of (p - x0)' Qm (p - x0), and the minimiser. Exact: if x0 is inside
    the minimum is 0, otherwise it lies on one of the 4 edges (1D quadratic, clamped)."""
    m = R.T @ (x0 - center)  # x0 in the box frame
    Qs = R.T @ Qm @ R
    if np.all(np.abs(m) <= half):
        return 0.0, x0.copy()
    h0, h1 = half
    corners = [np.array(v) for v in ((-h0, -h1), (h0, -h1), (h0, h1), (-h0, h1))]
    best, best_p = math.inf, None
    for k in range(4):
        p0, p1 = corners[k], corners[(k + 1) % 4]
        dv = p1 - p0
        t = float(dv @ Qs @ (m - p0)) / float(dv @ Qs @ dv)
        t = min(max(t, 0.0), 1.0)
        r = p0 + t * dv - m
        q = float(r @ Qs @ r)
        if q < best:
            best, best_p = q, p0 + t * dv
    return best, center + R @ best_p


def _ellipse_mahalanobis(mu, S, center, Amat):
    """Mahalanobis distance from mu to the ellipse and the closest point. In whitened
    coordinates z (z ~ N(0, I)) the ellipse is (z - b)' E (z - b) <= 1; the closest point to
    the origin is z = b + y with y_j = -b_j / (1 + t e_j), t >= 0 solving y'Ey = 1."""
    Pc = np.linalg.cholesky(S)
    e, K = np.linalg.eigh(Pc.T @ Amat @ Pc)
    b = K.T @ np.linalg.solve(Pc, center - mu)
    if float(b @ (e * b)) <= 1.0:
        return 0.0, mu.copy()

    def phi(t):
        return float(np.sum(e * (b / (1.0 + t * e)) ** 2)) - 1.0

    lo, hi = 0.0, 1.0
    while phi(hi) > 0.0:
        hi *= 2.0
    for _ in range(100):  # bisection, phi is decreasing in t
        mid = 0.5 * (lo + hi)
        if phi(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    z = b - b / (1.0 + t * e)
    return float(np.linalg.norm(z)), mu + Pc @ (K @ z)


def build_car_map():
    """
    The car environment of the paper (car2D.h initEnvironment()): a 19 x 19 room with
    walls at x, y = +-9.5, four notches on the walls and a block in the middle.
    The boxes are the C++ world.addBox boxes clipped to the inside of the walls, so this map
    describes exactly the same free space as the BSP polygon used by lqgmp_truncate.py.
    """
    halfplanes = [
        {"name": "wall_bottom", "a": [0.0, -1.0], "b": 9.5},  # y <= -9.5
        {"name": "wall_left", "a": [-1.0, 0.0], "b": 9.5},  # x <= -9.5
        {"name": "wall_right", "a": [1.0, 0.0], "b": 9.5},  # x >= 9.5
        {"name": "wall_top", "a": [0.0, 1.0], "b": 9.5},  # y >= 9.5
    ]
    boxes = [  # world.addBox(width, height, x, y), clipped to |x|, |y| <= 9.5
        {"name": "notch_left", "center": [-8.5, -3.0], "size": [2.0, 5.0], "angle": 0.0},
        {"name": "notch_right", "center": [6.75, -3.0], "size": [5.5, 5.0], "angle": 0.0},
        {"name": "notch_top", "center": [-3.0, 6.75], "size": [5.0, 5.5], "angle": 0.0},
        {"name": "notch_bottom", "center": [-3.0, -8.5], "size": [5.0, 2.0], "angle": 0.0},
        {"name": "block_center", "center": [-3.0, -3.0], "size": [5.0, 5.0], "angle": 0.0},
    ]
    m = ObstacleMap(halfplanes, boxes, [])
    m.validate()
    return m


# =============================================================================
# The estimator


def preprocess(model, path_x, path_u, dt, omap, P_init=None):
    """Jacobians and sensor noise along the nominal plan, LQR gains L[k], Kalman gains K[k].
    P_init: covariance of the initial estimation error (true - estimate); default model.P0."""
    l = len(path_x)
    XD, UD, MD, ZD = model.XDIM, model.UDIM, model.MDIM, model.ZDIM
    A = [np.zeros((XD, XD)) for _ in range(l)]
    B = [np.zeros((XD, UD)) for _ in range(l)]
    V = [np.zeros((XD, MD)) for _ in range(l)]
    H = [np.zeros((ZD, XD)) for _ in range(l)]
    W = [np.zeros((ZD, ZD)) for _ in range(l)]
    N = [np.zeros((ZD, ZD)) for _ in range(l)]
    L = [np.zeros((UD, XD)) for _ in range(l)]
    K = [np.zeros((XD, ZD)) for _ in range(l)]

    for k in range(1, l):
        # A[k] takes stage k-1 to stage k
        x, u = path_x[k - 1], path_u[k - 1]
        A[k], B[k], V[k] = model.dfdx(x, u, dt), model.dfdu(x, u, dt), model.dfdm(x, u, dt)
        # z_k is measured at stage k (KNOWN_ISSUES #4 fixed)
        H[k], W[k] = model.dhdx(path_x[k]), model.dhdn(path_x[k])
        N[k] = model.meas_noise_cov(path_x[k], omap)

    # LQR: backward Riccati recursion
    S = model.C_COST.copy()
    for k in range(l - 2, -1, -1):
        Bn, An = B[k + 1], A[k + 1]
        L[k] = -np.linalg.inv(Bn.T @ S @ Bn + model.D_COST) @ Bn.T @ S @ An
        S = model.C_COST + An.T @ S @ An + An.T @ S @ Bn @ L[k]

    # Kalman filter: forward recursion
    P = (model.P0 if P_init is None else P_init).copy()
    for k in range(1, l):
        P = A[k] @ P @ A[k].T + V[k] @ model.M_NOISE @ V[k].T
        K[k] = P @ H[k].T @ np.linalg.inv(H[k] @ P @ H[k].T + W[k] @ N[k] @ W[k].T)
        P = (np.eye(XD) - K[k] @ H[k]) @ P

    return A, B, V, H, W, N, L, K


def lift(mean, S, T, mean_z, cov_z):
    """
    Extend moments of z = T x (a few coordinates, e.g. the position) to the full state x.

    In a joint Gaussian, x = mu + G (z - mu_z) + eps with G = S T' (T S T')^-1 and eps
    independent of z. Restricting z to any region changes only the distribution of z, so
        mean_x = mu + G (mean_z - mu_z),      cov_x = S + G (cov_z - S_z) G'
    exactly, whatever the region.
    """
    Sz = T @ S @ T.T
    G = S @ T.T @ np.linalg.inv(Sz)
    return mean + G @ (np.asarray(mean_z) - T @ mean), S + G @ (np.asarray(cov_z) - Sz) @ G.T


def overlap_moments(shape_fn, mu3, S3, b):
    """
    Moments of (p, s) ~ N(mu3, S3) (p = first two entries, s = third) restricted to
    {p in obstacle} and {s >= b}: the overlap of a position obstacle with a state constraint.

    Exact up to adaptive quadrature: conditioned on s, p is Gaussian,
        p | s ~ N(mu_p + g (s - mu_s), S_pp - g g' var_s),   g = S_ps / var_s,
    and the obstacle moments of that Gaussian are given by shape_fn (the same closed forms as
    for the obstacle alone). Integrating them over s >= b (scipy quad_vec, one adaptive pass
    for all the moments at once) gives the zeroth, first and second moments of the overlap.
    Works for any obstacle shape (half plane, wedge, box, ellipse).
    """
    mu_p, mu_s = mu3[:2], mu3[2]
    vs = S3[2, 2]
    sd = math.sqrt(vs)
    g = S3[:2, 2] / vs
    Sc = S3[:2, :2] - np.outer(g, g) * vs
    Sc = 0.5 * (Sc + Sc.T) + 1e-14 * np.trace(S3[:2, :2]) * np.eye(2)
    tau = (b - mu_s) / sd
    if tau > 12.0:
        return 0.0, mu3.copy(), S3.copy()
    t_lo, t_hi = max(tau, -12.0), max(tau, 0.0) + 12.0

    def integrand(t):
        ds = sd * t
        m0, m, C = shape_fn(mu_p + g * ds, Sc)
        w = m0 * math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)
        d = m - mu_p
        return w * np.array([1.0, d[0], d[1], ds,
                             C[0, 0] + d[0] * d[0], C[0, 1] + d[0] * d[1], C[1, 1] + d[1] * d[1],
                             d[0] * ds, d[1] * ds, ds * ds])

    v = quad_vec(integrand, t_lo, t_hi, epsabs=1e-14, epsrel=1e-10)[0]
    w = v[0]
    if w <= 1e-300:
        return 0.0, mu3.copy(), S3.copy()
    md = v[1:4] / w
    M2 = np.array([[v[4], v[5], v[7]], [v[5], v[6], v[8]], [v[7], v[8], v[9]]]) / w
    cov = M2 - np.outer(md, md)
    return w, mu3 + md, 0.5 * (cov + cov.T)


def truncate_stage(mean, S, omap, model, cutoff=MAHAL_CUTOFF):
    """
    Split N(mean, S) (full state [true state; estimate]) into the collision part of each
    nearby obstacle, of each state constraint, and the free part (approach A).

    Returns (free mass, free mean, free cov, collisions), collisions being a list of
    (key, mass, mean, cov) with key = global obstacle id (int) or ("state", index).
    The free part is moment matched to a Gaussian.
    """
    n = len(mean)
    Tpos = np.zeros((SDIM, n))
    Tpos[0, 0] = Tpos[1, 1] = 1.0
    mu, Sp = mean[:SDIM], S[:SDIM, :SDIM]

    # raw moments about `mean` of each collision part: [w, w d, w (C + d d')]
    parts = {}

    def acc(key, w, m, C, sign):
        d = m - mean
        e = parts.setdefault(key, [0.0, np.zeros(n), np.zeros((n, n))])
        e[0] += sign * w
        e[1] += sign * w * d
        e[2] += sign * w * (C + np.outer(d, d))

    # position obstacles
    near = omap.query(mu, Sp, cutoff)
    shapes = {}  # gid -> moments function of a 2D Gaussian (for the overlaps)
    for _, gid, _ in near:
        fn = (lambda m_, S_, gid=gid: omap.collision_moments(gid, m_, S_))
        w, m, C = fn(mu, Sp)
        if w > 0.0:
            m8, C8 = lift(mean, S, Tpos, m, C)
            acc(gid, w, m8, C8, +1.0)
            shapes[gid] = fn

    # overlapping half planes: subtract each wedge once, from the farther wall
    wedges = []
    hp_ids = [gid for _, gid, _ in near if gid < omap.n_hp and gid in shapes]
    for x, i in enumerate(hp_ids):
        for j in hp_ids[x + 1:]:
            if abs(float(omap.hp_a[i] @ omap.hp_a[j])) > 1.0 - 1e-12:
                continue  # parallel: opposite walls are disjoint
            fn = (lambda m_, S_, i=i, j=j: wedge_moments(m_, S_, omap.hp_a[i], omap.hp_b[i],
                                                         omap.hp_a[j], omap.hp_b[j]))
            w, m, C = fn(mu, Sp)
            if w > 0.0:
                m8, C8 = lift(mean, S, Tpos, m, C)
                acc(j, w, m8, C8, -1.0)
                wedges.append(fn)

    # state constraints a'x >= b on the true state (e.g. battery empty)
    for ci, con in enumerate(model.STATE_CONSTRAINTS):
        a = np.zeros(n)
        a[:model.XDIM] = con["a"]
        b = float(con["b"])
        ms, vs = float(a @ mean), float(a @ S @ a)
        if (b - ms) / math.sqrt(vs) > cutoff:
            continue
        key = ("state", ci)
        w, ym, yv = tail_moments(ms, vs, b)
        m8, C8 = lift(mean, S, a[None, :], [ym], [[yv]])
        acc(key, w, m8, C8, +1.0)
        # exact overlaps with the position obstacles: they stay with the collision outcome
        T3 = np.vstack([Tpos, a])
        mu3, S3 = T3 @ mean, T3 @ S @ T3.T
        for fn, sign in [(fn, -1.0) for fn in shapes.values()] + [(fn, +1.0) for fn in wedges]:
            w, m3, C3 = overlap_moments(fn, mu3, S3, b)
            if w > 0.0:
                m8, C8 = lift(mean, S, T3, m3, C3)
                acc(key, w, m8, C8, sign)

    # free part = total - collision parts
    w_free = 1.0 - sum(v[0] for v in parts.values())
    collisions = []
    for key, (w, m1, m2) in parts.items():
        if w <= 0.0:
            continue
        cov = m2 / w - np.outer(m1 / w, m1 / w)
        collisions.append((key, w, mean + m1 / w, 0.5 * (cov + cov.T)))
    if w_free <= 1e-12:
        return 0.0, mean.copy(), S.copy(), collisions
    m1_free = -sum((v[1] for v in parts.values()), np.zeros(n))
    m2_free = S - sum((v[2] for v in parts.values()), np.zeros((n, n)))
    d_free = m1_free / w_free
    cov_free = m2_free / w_free - np.outer(d_free, d_free)
    return w_free, mean + d_free, 0.5 * (cov_free + cov_free.T), collisions


class Heatmap:
    """
    Debug raster of where the robot is (see compute_collision_outcomes(heat_res=...)).

    At every stage k the a priori position Gaussian N(mu_k, S_k), weighted by the probability
    of having survived until k, is evaluated at the cell centres (density x cell area, a good
    approximation when the cell is small compared with sigma; only cells within HEAT_SIGMAS
    sigma of the mean are evaluated) and added to the grid:
      * free cells:     visits[c] = sum_k P(alive at k) P(p_k in c) = expected number of STAGES
                        spent in c. It can exceed 1 (slow stretches look brighter); it is not
                        the probability of passing through c, which would need the joint
                        distribution over time. visits_max[c] = max_k (...) is a lower bound
                        of that probability, min(1, visits[c]) an upper bound.
      * obstacle cells: collision[c] = the same sum. That mass is exactly the part absorbed
                        by the collision at that stage, so collision[c] is the probability of
                        colliding in c, and its total is close to P(collision) (up to the
                        density x area approximation).
    """

    HEAT_SIGMAS = 5.0

    def __init__(self, omap, res, margin=0.5):
        self.res = res
        self.x0, self.y0, self.xc, self.yc, self.label = omap.rasterize(res, margin)
        self.visits = np.zeros(self.xc.shape)
        self.visits_max = np.zeros(self.xc.shape)

    def add(self, mu, S, weight):
        r = self.HEAT_SIGMAS * math.sqrt(np.linalg.eigvalsh(S)[-1])
        i0 = max(int((mu[0] - r - self.x0) / self.res), 0)
        i1 = min(int((mu[0] + r - self.x0) / self.res) + 1, self.xc.shape[1])
        j0 = max(int((mu[1] - r - self.y0) / self.res), 0)
        j1 = min(int((mu[1] + r - self.y0) / self.res) + 1, self.xc.shape[0])
        if i0 >= i1 or j0 >= j1:
            return
        dx = self.xc[j0:j1, i0:i1] - mu[0]
        dy = self.yc[j0:j1, i0:i1] - mu[1]
        Si = np.linalg.inv(S)
        q = Si[0, 0] * dx * dx + 2.0 * Si[0, 1] * dx * dy + Si[1, 1] * dy * dy
        val = weight * self.res ** 2 * np.exp(-0.5 * q) / (2.0 * math.pi * math.sqrt(np.linalg.det(S)))
        self.visits[j0:j1, i0:i1] += val
        np.maximum(self.visits_max[j0:j1, i0:i1], val, out=self.visits_max[j0:j1, i0:i1])

    @property
    def free(self):
        """Expected number of stages spent in each free cell."""
        return np.where(self.label < 0, self.visits, 0.0)

    @property
    def free_lower(self):
        """Lower bound of the probability of passing through each free cell (plotted)."""
        return np.where(self.label < 0, self.visits_max, 0.0)

    @property
    def collision(self):
        return np.where(self.label >= 0, self.visits, 0.0)


def plot_heatmap(res, omap, path_x, filename, title=""):
    """Save the debug heatmap: lower bound of the probability of passing through each free
    cell (Heatmap.free_lower; the expected number of stages, Heatmap.free, is also available),
    collision probability per cell in obstacles, nominal path, and the 2-sigma ellipse of each
    collision outcome."""
    import matplotlib
    matplotlib.use("Agg")
    with warnings.catch_warnings():  # Ubuntu: apt and pip matplotlib side by side (Axes3D)
        warnings.simplefilter("ignore")
        import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Ellipse

    hm = res["heatmap"]
    ext = (hm.x0, hm.x0 + hm.xc.shape[1] * hm.res, hm.y0, hm.y0 + hm.xc.shape[0] * hm.res)
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.imshow(np.where(hm.label >= 0, 1.0, np.nan), origin="lower", extent=ext, cmap="Greys",
              vmin=0, vmax=3, interpolation="nearest")
    free = np.ma.masked_less_equal(hm.free_lower, 1e-6)
    col = np.ma.masked_less_equal(hm.collision, 1e-6)
    im1 = ax.imshow(free, origin="lower", extent=ext, cmap="viridis", interpolation="nearest",
                    norm=LogNorm(vmin=1e-6, vmax=max(float(hm.free_lower.max()), 1e-5)))
    im2 = ax.imshow(col, origin="lower", extent=ext, cmap="autumn_r", interpolation="nearest",
                    norm=LogNorm(vmin=1e-6, vmax=max(float(hm.collision.max()), 1e-5)))
    ax.plot(path_x[:, 0], path_x[:, 1], "w--", lw=0.8, label="nominal plan")
    for o in res["outcomes"]:
        if not isinstance(o["id"], (int, np.integer)):
            continue  # state constraints (e.g. battery empty) are not places
        m, C = o["mean"][:2], o["cov"][:2, :2]
        ev, evec = np.linalg.eigh(C)
        ang = math.degrees(math.atan2(evec[1, 1], evec[0, 1]))
        ax.add_patch(Ellipse(m, 4 * math.sqrt(ev[1]), 4 * math.sqrt(ev[0]), angle=ang,
                             fill=False, ec="red", lw=1.2))
        ax.annotate(f"{o['obstacle']}\nP={o['probability']:.3f}", m, color="red", fontsize=8,
                    xytext=(6, 6), textcoords="offset points")
    s = res["survival"]
    ax.plot(*s["mean"][:2], "w*", ms=10, label=f"end, no collision (P={s['probability']:.3f})")
    for z in getattr(omap, "zones", []):
        h = 0.5 * np.array(z["size"])
        loc = np.array([[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]], [-h[0], -h[1]]])
        pts = np.array(z["center"]) + loc @ rot(z.get("angle", 0.0)).T
        ax.plot(pts[:, 0], pts[:, 1], "c:", lw=1.2)
        ax.annotate(f"{z.get('name', 'zone')}" + (f" (GPS {z['gps_sigma']} m)" if "gps_sigma" in z else ""),
                    pts[2], color="c", fontsize=8, ha="right", va="bottom")
    fig.colorbar(im1, ax=ax, orientation="horizontal", fraction=0.035, pad=0.05,
                 label="free space: lower bound of P(passing through the cell) = max over stages")
    fig.colorbar(im2, ax=ax, orientation="horizontal", fraction=0.035, pad=0.16,
                 label="obstacle: probability of colliding in the cell")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    p_obst = sum(o["probability"] for o in res["outcomes"] if isinstance(o["id"], (int, np.integer)))
    others = "".join(f"   P({o['obstacle']}) = {o['probability']:.4f}" for o in res["outcomes"]
                     if not isinstance(o["id"], (int, np.integer)))
    ax.set_title(title + f"\nP(hitting an obstacle) = {p_obst:.4f}{others}\n"
                 f"cell {hm.res} m, sum of the obstacle cells = {hm.collision.sum():.4f}", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, facecolor="0.3", labelcolor="w")
    fig.savefig(filename, dpi=130, bbox_inches="tight")
    plt.close(fig)



def initial_distribution(model, path_x0, init=None):
    """
    Initial Gaussian of [true state; estimate] (absolute, 2*XDIM) as (mean, cov).

    init = None: the default of the paper: the robot starts at the plan's first state and
           knows it is there up to P0, i.e. estimate = x*_0 exactly, true ~ N(x*_0, P0).
    init = (mean, cov) with XDIM entries: a noisy start position "the robot believes it is
           at `mean`, the true state is N(mean, cov)": estimate = mean exactly, true state
           N(mean, cov). Use this when the plan is computed online, from the robot's actual
           estimate.
    init = (mean, cov) with 2*XDIM entries: a full joint Gaussian of [true state; estimate],
           e.g. the "end reached" outcome of a previous action (result["survival"]). Use this
           to predict a sequence of actions in advance: across executions the robot ends the
           previous action believing different things, and that spread is kept.
    The plan should start at (or near) the mean: the method linearises around the plan, and
    the initial mean enters as a deviation from path_x[0].
    """
    XD = model.XDIM
    if init is None:
        mean = np.concatenate([path_x0, path_x0])
        cov = np.zeros((2 * XD, 2 * XD))
        cov[:XD, :XD] = model.P0
        return mean, cov
    m, C = np.asarray(init[0], dtype=float), np.asarray(init[1], dtype=float)
    if m.shape == (XD,) and C.shape == (XD, XD):
        cov = np.zeros((2 * XD, 2 * XD))
        cov[:XD, :XD] = C
        return np.concatenate([m, m]), cov
    if m.shape == (2 * XD,) and C.shape == (2 * XD, 2 * XD):
        return m.copy(), 0.5 * (C + C.T)
    raise ValueError(f"initial mean / covariance must have {XD} or {2 * XD} entries")


def compute_collision_outcomes(model, path_x, path_u, omap, dt=None, cutoff=MAHAL_CUTOFF, heat_res=None,
                               init=None):
    """
    Propagate the plan with absorbing collisions and return the outcomes.

    At every stage k (the last one included):
      1. the a priori Gaussian of [true state; estimate] (absolute) is split into the
         collision part of each nearby obstacle / state constraint and the free part
         (truncate_stage);
      2. each collision part, weighted by the probability of having survived until k, is
         added to the outcome of its obstacle (absorbing: it is not propagated);
      3. only the free part is propagated to stage k+1 with the closed-loop LQR + Kalman
         dynamics.

    Outcomes are accumulated as raw moments of a mixture over time. With w_k the probability
    of FIRST colliding with obstacle j at stage k:
        P_j = sum_k w_k
        E[x | hit j]  = sum_k w_k mean_k / P_j
        Cov[x | hit j] = sum_k w_k (cov_k + mean_k mean_k') / P_j - E E'
        E[t | hit j]  = sum_k w_k t_k / P_j,   Var[t | hit j] likewise with t_k^2
    This is the exact mean and covariance of the mixture (each component's exact moments are
    known). It is a single-Gaussian summary: if the robot can hit the same obstacle in two
    separate places, the mean falls between them (keep per-stage records, returned in
    'history', for a finer picture). Absolute states are used, never deviations, because each
    deviation y_k is relative to a different nominal state x*_k.

    The outcomes are 2*XDIM-dimensional: [true state; estimated state]. The estimate tells
    what the robot believed when it collided. For efficiency the true-state part alone is
    enough to describe where the robot hits: keep mean[:XDIM], cov[:XDIM, :XDIM].
    (The propagation itself must stay 2*XDIM: the controller acts on the estimate.)

    With heat_res (cell size in m) a debug Heatmap is also accumulated (see Heatmap).

    init: the initial distribution (default: plan start with uncertainty P0); see
    initial_distribution() for the accepted forms, including a previous action's
    result["survival"] (mean, cov) to chain actions.
    """
    t0 = time.perf_counter()
    dt = model.DT_DEFAULT if dt is None else dt
    path_x = np.asarray(path_x, dtype=float)
    path_u = np.asarray(path_u, dtype=float)
    l = len(path_x)
    XD, MD, ZD = model.XDIM, model.MDIM, model.ZDIM
    mean0, R0 = initial_distribution(model, path_x[0], init)
    gap = float(np.linalg.norm(mean0[:SDIM] - path_x[0, :SDIM]))
    if gap > max(1.0, 5.0 * math.sqrt(np.linalg.eigvalsh(R0[:SDIM, :SDIM])[-1])):
        warnings.warn(f"the initial mean is {gap:.2f} m from the start of the plan: the method "
                      "linearises around the plan, so the plan should start where the robot is")
    # the Kalman gains start from the covariance of the estimation error (true - estimate)
    Terr = np.hstack([np.eye(XD), -np.eye(XD)])
    A, B, V, H, W, N, L, K = preprocess(model, path_x, path_u, dt, omap, P_init=Terr @ R0 @ Terr.T)

    n = 2 * XD
    names = {gid: nm for gid, nm in enumerate(omap.names)}
    names.update({("state", ci): c["name"] for ci, c in enumerate(model.STATE_CONSTRAINTS)})
    acc = {}  # key -> [w, m1, m2, t1, t2]
    history = []  # per stage: (k, survival before k, {name: probability of colliding at k})

    y = mean0 - np.concatenate([path_x[0], path_x[0]])  # deviation of the mean from [x*_k; x*_k]
    R = R0.copy()
    ps = 1.0  # probability of no collision so far
    free_mean, free_cov = None, None
    heat = Heatmap(omap, heat_res) if heat_res else None

    for k in range(l):
        xnom = np.concatenate([path_x[k], path_x[k]])
        if heat is not None:
            heat.add((xnom + y)[:SDIM], R[:SDIM, :SDIM], ps)
        w_free, free_mean, free_cov, cols = truncate_stage(xnom + y, R, omap, model, cutoff)

        tk = k * dt
        step = {}
        for key, w, m, C in cols:
            wk = ps * w
            e = acc.setdefault(key, [0.0, np.zeros(n), np.zeros((n, n)), 0.0, 0.0])
            e[0] += wk
            e[1] += wk * m
            e[2] += wk * (C + np.outer(m, m))
            e[3] += wk * tk
            e[4] += wk * tk * tk
            step[names[key]] = wk
        history.append((k, ps, step))
        ps *= w_free

        if k == l - 1 or ps <= 0.0:
            break
        # propagate the free part to stage k+1 (nominal Jacobians, KNOWN_ISSUES #3 fixed)
        j = k + 1
        F = np.block([
            [A[j], B[j] @ L[k]],
            [K[j] @ H[j] @ A[j], A[j] + B[j] @ L[k] - K[j] @ H[j] @ A[j]],
        ])
        G = np.block([
            [V[j], np.zeros((XD, ZD))],
            [K[j] @ H[j] @ V[j], K[j] @ W[j]],
        ])
        Q = np.zeros((MD + ZD, MD + ZD))
        Q[:MD, :MD] = model.M_NOISE
        Q[MD:, MD:] = N[j]
        y = F @ (free_mean - xnom)
        R = F @ free_cov @ F.T + G @ Q @ G.T

    outcomes = []
    for key, (P, m1, m2, t1, t2) in acc.items():
        if P <= 0.0:
            continue
        mean = m1 / P
        cov = m2 / P - np.outer(mean, mean)
        et = t1 / P
        outcomes.append({
            "obstacle": names[key], "id": key, "probability": float(P),
            "mean": mean, "cov": 0.5 * (cov + cov.T),
            "time_mean": float(et), "time_std": float(math.sqrt(max(t2 / P - et * et, 0.0))),
        })
    outcomes.sort(key=lambda o: -o["probability"])
    survival = {"obstacle": None, "probability": float(ps), "mean": free_mean, "cov": free_cov,
                "time_mean": (l - 1) * dt, "time_std": 0.0}
    return {
        "p_collision": float(sum(o["probability"] for o in outcomes)),
        "outcomes": outcomes,
        "survival": survival,
        "history": history,
        "heatmap": heat,
        "time_ms": 1000.0 * (time.perf_counter() - t0),
    }


# =============================================================================
# Plans


def read_path(filename, model):
    """Read the first plan of a plan file: the length l, then l x (x[XDIM], u[UDIM])."""
    with open(filename) as fh:
        v = fh.read().split()
    n = int(v[0])
    w = model.XDIM + model.UDIM
    data = np.array([float(s) for s in v[1:1 + w * n]]).reshape(n, w)
    return data[:, :model.XDIM], data[:, model.XDIM:]


# =============================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=DEFAULT_ROBOT, help="robot model file (default: robot_dynamic_model/car2d.py)")
    ap.add_argument("--path", help="plan file (default: the robot model's default plan)")
    ap.add_argument("--dt", type=float, help="time step (default: the plan's / the robot model's)")
    ap.add_argument("--map", help="map file (JSON); default: the robot model's default map, or the car map")
    ap.add_argument("--save-map", help="write the map in use to this JSON file and exit")
    ap.add_argument("--cutoff", type=float, default=MAHAL_CUTOFF, help="skip obstacles beyond this many sigma")
    ap.add_argument("--heatmap", help="write the debug heatmap to this image file (e.g. out/heat.png)")
    ap.add_argument("--heat-res", type=float, default=0.1, help="heatmap cell size in m (default 0.1)")
    ap.add_argument("--init", help="initial distribution, JSON {\"mean\": [...], \"cov\": [[...]]} with "
                                   "XDIM entries (noisy start) or 2*XDIM ([true; estimate], e.g. a saved end)")
    ap.add_argument("--save-end", help="write the 'end reached' outcome (probability, mean, cov) to this JSON "
                                       "file, usable as --init of the next action")
    args = ap.parse_args()

    model = load_model(args.robot)
    if args.map:
        omap = ObstacleMap.load(args.map)
    elif hasattr(model, "default_map"):
        omap = model.default_map()
    else:
        omap = build_car_map()
    if args.save_map:
        omap.save(args.save_map)
        print(f"Map written to {args.save_map}")
        return

    if args.path:
        path_x, path_u = read_path(args.path, model)
        dt, name = model.DT_DEFAULT, args.path
    else:
        path_x, path_u, dt, name = model.default_plan()
    if args.dt is not None:
        dt = args.dt

    init = None
    if args.init:
        with open(args.init) as fh:
            d = json.load(fh)
        init = (d["mean"], d["cov"])
    res = compute_collision_outcomes(model, path_x, path_u, omap, dt=dt, cutoff=args.cutoff,
                                     heat_res=args.heat_res if args.heatmap else None, init=init)

    XD = model.XDIM
    np.set_printoptions(precision=3, suppress=True)
    print(f"Robot: {model.NAME}")
    print(f"Plan: {name} ({len(path_x)} stages, dt = {dt})   [{res['time_ms']:.0f} ms]")
    print(f"  P(failure: any obstacle or state constraint) = {res['p_collision']:.6f}"
          f"    P(end reached) = {res['survival']['probability']:.6f}"
          f"    sum = {res['p_collision'] + res['survival']['probability']:.12f}")
    print(f"  Outcomes (true state ({', '.join(model.STATE_NAMES)}) at collision: mean, std of x, y; time):")
    for o in res["outcomes"]:
        m, C = o["mean"], o["cov"]
        print(f"    {o['obstacle']:14s} P = {o['probability']:.6f}   mean = {m[:XD]}   "
              f"std(x,y) = ({math.sqrt(C[0, 0]):.3f}, {math.sqrt(C[1, 1]):.3f})   "
              f"t = {o['time_mean']:.2f} +- {o['time_std']:.2f} s")
    s = res["survival"]
    print(f"    {'(no collision)':14s} P = {s['probability']:.6f}   mean = {s['mean'][:XD]}   "
          f"std(x,y) = ({math.sqrt(s['cov'][0, 0]):.3f}, {math.sqrt(s['cov'][1, 1]):.3f})   t = {s['time_mean']:.2f} s")
    if args.heatmap:
        plot_heatmap(res, omap, path_x, args.heatmap, title=f"{model.NAME}\n{name}")
        print(f"  Heatmap written to {args.heatmap}")
    if args.save_end:
        with open(args.save_end, "w") as fh:
            json.dump({"probability": s["probability"], "mean": s["mean"].tolist(), "cov": s["cov"].tolist(),
                       "state": [f"true_{v}" for v in model.STATE_NAMES] + [f"est_{v}" for v in model.STATE_NAMES]},
                      fh, indent=1)
        print(f"  End outcome written to {args.save_end}")


if __name__ == "__main__":
    main()
