#!/usr/bin/env python3
"""
Checks of the moment routines in lqgmp_obstacles.py against independent computations:
adaptive 2D quadrature (scipy dblquad) of the Gaussian density over the obstacle, and
scipy's multivariate normal cdf. Run:  python3 test_moments.py
"""

import math
import os
import sys
import tempfile

import numpy as np
from scipy import integrate
from scipy.stats import multivariate_normal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lqgmp_obstacles as lo  # noqa: E402

rng = np.random.default_rng(0)
FAILS = []


def check(name, got, ref, tol):
    err = float(np.max(np.abs(np.asarray(got) - np.asarray(ref))))
    ok = err <= tol
    print(f"  {'ok  ' if ok else 'FAIL'} {name:48s} max abs err {err:.2e} (tol {tol:.0e})")
    if not ok:
        FAILS.append(name)


def random_gaussian(scale=1.0):
    Lm = rng.normal(size=(2, 2)) * scale
    S = Lm @ Lm.T + 0.05 * scale ** 2 * np.eye(2)
    return rng.normal(size=2) * scale, S


def quad_moments(mu, S, x_lo, x_hi, y_lo, y_hi):
    """Moments of N(mu, S) over {x_lo <= x <= x_hi, y_lo(x) <= y <= y_hi(x)} by dblquad."""
    Si = np.linalg.inv(S)
    cst = 1.0 / (2 * math.pi * math.sqrt(np.linalg.det(S)))

    def dens(y, x):
        d = np.array([x, y]) - mu
        return cst * math.exp(-0.5 * d @ Si @ d)

    def q(fun):
        return integrate.dblquad(lambda y, x: fun(x, y) * dens(y, x), x_lo, x_hi, y_lo, y_hi,
                                 epsabs=1e-14, epsrel=1e-12)[0]

    m0 = q(lambda x, y: 1.0)
    mx, my = q(lambda x, y: x) / m0, q(lambda x, y: y) / m0
    cxx = q(lambda x, y: x * x) / m0 - mx * mx
    cxy = q(lambda x, y: x * y) / m0 - mx * my
    cyy = q(lambda x, y: y * y) / m0 - my * my
    return m0, np.array([mx, my]), np.array([[cxx, cxy], [cxy, cyy]])


def compare(name, got, ref, tol=1e-7):
    check(name + " mass", got[0], ref[0], tol)
    check(name + " mean", got[1], ref[1], tol * 10)
    check(name + " cov", got[2], ref[2], tol * 10)


print("bivariate normal cdf (Owen's T) vs scipy multivariate_normal.cdf")
errs = []
for _ in range(200):
    h, k = rng.normal(size=2) * 2
    r = rng.uniform(-0.99, 0.99)
    ref = multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([h, k])
    errs.append(lo.bvn_cdf(h, k, r) - ref)
check("200 random points", errs, np.zeros(len(errs)), 1e-6)  # scipy's own accuracy ~1e-6..1e-8
check("h = 0, k = 0, rho = 0.5", lo.bvn_cdf(0.0, 0.0, 0.5), 0.25 + math.asin(0.5) / (2 * math.pi), 1e-12)

print("half plane vs quadrature (finite strip wide enough)")
for t in range(3):
    mu, S = random_gaussian()
    ang = rng.uniform(0, 2 * math.pi)
    a = np.array([math.cos(ang), math.sin(ang)])
    b = float(a @ mu) + rng.uniform(-1, 2) * math.sqrt(a @ S @ a)
    got = lo.halfplane_moments(mu, S, a, b)
    # quadrature in the rotated frame where the half plane is u >= b
    Rm = np.array([[a[0], a[1]], [-a[1], a[0]]])
    mu_r, S_r = Rm @ mu, Rm @ S @ Rm.T
    sd = math.sqrt(S_r[1, 1])
    ref = quad_moments(mu_r, S_r, b, mu_r[0] + 12 * math.sqrt(S_r[0, 0]),
                       lambda x: mu_r[1] - 12 * sd, lambda x: mu_r[1] + 12 * sd)
    ref = (ref[0], Rm.T @ ref[1], Rm.T @ ref[2] @ Rm)
    compare(f"half plane #{t}", got, ref)

print("rotated box vs quadrature")
for t in range(4):
    mu, S = random_gaussian()
    c = mu + rng.normal(size=2)
    half = rng.uniform(0.2, 1.5, size=2)
    ang = rng.uniform(0, math.pi)
    R = lo.rot(ang)
    got = lo.box_moments(mu, S, c, R, half)
    mu_s, S_s = R.T @ (mu - c), R.T @ S @ R
    ref = quad_moments(mu_s, S_s, -half[0], half[0], lambda x: -half[1], lambda x: half[1])
    ref = (ref[0], c + R @ ref[1], R @ ref[2] @ R.T)
    compare(f"box #{t}", got, ref)

print("wedge (two half planes) vs quadrature")
for t in range(3):
    mu, S = random_gaussian()
    a1 = np.array([1.0, 0.0])
    ang = rng.uniform(0.3, 2.8)
    a2 = np.array([math.cos(ang), math.sin(ang)])
    b1 = float(a1 @ mu) + rng.uniform(-1, 1)
    b2 = float(a2 @ mu) + rng.uniform(-1, 1)
    got = lo.wedge_moments(mu, S, a1, b1, a2, b2)
    # region x >= b1 and a2.(x,y) >= b2, integrate on a large window
    W = 12 * math.sqrt(max(np.linalg.eigvalsh(S)))
    if a2[1] > 0:
        ylo = lambda x: max((b2 - a2[0] * x) / a2[1], mu[1] - W)  # noqa: E731
        yhi = lambda x: mu[1] + W  # noqa: E731
    else:
        ylo = lambda x: mu[1] - W  # noqa: E731
        yhi = lambda x: min((b2 - a2[0] * x) / a2[1], mu[1] + W)  # noqa: E731
    ref = quad_moments(mu, S, b1, mu[0] + W, ylo, yhi)
    compare(f"wedge #{t}", got, ref, tol=2e-7)

print("ellipse (Arismendi & Broda / Ruben series) vs quadrature")
for t in range(5):
    mu, S = random_gaussian()
    r = rng.uniform(0.3, 1.5, size=2)
    ang = rng.uniform(0, math.pi)
    R = lo.rot(ang)
    c = mu + rng.normal(size=2) * 1.5
    A = R @ np.diag(1 / r ** 2) @ R.T
    got = lo.ellipse_moments(mu, S, c, A)
    mu_s, S_s = R.T @ (mu - c), R.T @ S @ R
    ref = quad_moments(mu_s, S_s, -r[0], r[0],
                       lambda x: -r[1] * math.sqrt(max(1 - (x / r[0]) ** 2, 0)),
                       lambda x: r[1] * math.sqrt(max(1 - (x / r[0]) ** 2, 0)))
    ref = (ref[0], c + R @ ref[1], R @ ref[2] @ R.T)
    compare(f"ellipse #{t}", got, ref)

# ellipse much larger than sigma, far away (large noncentrality: tests the scaling)
mu, S = np.array([0.0, 0.0]), np.diag([0.05 ** 2, 0.03 ** 2])
c, r = np.array([1.15, 0.1]), np.array([1.0, 0.6])
A = np.diag(1 / r ** 2)
got = lo.ellipse_moments(mu, S, c, A)
ref = quad_moments(mu - c, S, -r[0], r[0],
                   lambda x: -r[1] * math.sqrt(max(1 - (x / r[0]) ** 2, 0)),
                   lambda x: r[1] * math.sqrt(max(1 - (x / r[0]) ** 2, 0)))
ref = (ref[0], c + ref[1], ref[2])
check("large far ellipse mass (relative)", got[0] / ref[0], 1.0, 1e-6)
check("large far ellipse mean", got[1], ref[1], 1e-6)
check("large far ellipse cov", got[2], ref[2], 1e-8)

print("query: Mahalanobis distances against brute force on a dense grid of the obstacle")
mu, S = np.array([0.3, -0.2]), np.array([[0.5, 0.2], [0.2, 0.3]])
Si = np.linalg.inv(S)
m = lo.ObstacleMap([{"a": [1, 0], "b": 2.0}],
                   [{"center": [-1.5, 1.0], "size": [1.0, 0.6], "angle": 0.4}],
                   [{"center": [0.5, -2.0], "semi_axes": [0.7, 0.3], "angle": 1.0}])
res = {gid: d for d, gid, _ in m.query(mu, S, cutoff=100)}
check("half plane distance", res[0], (2.0 - 0.3) / math.sqrt(0.5), 1e-12)
uu, vv = np.meshgrid(np.linspace(-1, 1, 801), np.linspace(-1, 1, 801))
pts = np.stack([uu.ravel(), vv.ravel()], 1)
box_pts = np.array([-1.5, 1.0]) + (pts * [0.5, 0.3]) @ lo.rot(0.4).T
d_box = np.sqrt(np.min(np.einsum("ni,ij,nj->n", box_pts - mu, Si, box_pts - mu)))
check("box distance (grid)", res[1], d_box, 1e-3)
inside = np.sum(pts ** 2, 1) <= 1
el_pts = np.array([0.5, -2.0]) + (pts[inside] * [0.7, 0.3]) @ lo.rot(1.0).T
d_el = np.sqrt(np.min(np.einsum("ni,ij,nj->n", el_pts - mu, Si, el_pts - mu)))
check("ellipse distance (grid)", res[2], d_el, 1e-3)

CAR = lo.load_model(os.path.join(lo.HERE, "robot_dynamic_model", "car2d.py"))
DD = lo.load_model(os.path.join(lo.HERE, "robot_dynamic_model", "diffdrive_battery.py"))

print("truncate_stage conserves the total moments (collision parts + free part = Gaussian)")
omap = lo.build_car_map()
mean8 = np.array([9.0, 8.8, 0.5, 1.0, 9.0, 8.8, 0.5, 1.0])  # near the top-right corner
Lm = rng.normal(size=(8, 8)) * 0.15
S8 = Lm @ Lm.T + 0.01 * np.eye(8)
wf, mf, Cf, cols = lo.truncate_stage(mean8, S8, omap, CAR, cutoff=8)
tot0 = wf + sum(w for _, w, _, _ in cols)
tot1 = wf * mf + sum(w * m for _, w, m, _ in cols)
tot2 = wf * (Cf + np.outer(mf, mf)) + sum(w * (C + np.outer(m, m)) for _, w, m, C in cols)
check("mass", tot0, 1.0, 1e-12)
check("first moment", tot1, mean8, 1e-10)
check("second moment", tot2, S8 + np.outer(mean8, mean8), 1e-9)
# the corner wedge: collision mass of the union of the two walls, by quadrature
mu2, S2 = mean8[:2], S8[:2, :2]
sd = math.sqrt(max(np.linalg.eigvalsh(S2)))
union = 1 - quad_moments(mu2, S2, mu2[0] - 12 * sd, 9.5, lambda x: mu2[1] - 12 * sd, lambda x: 9.5)[0]
check("union of two walls (inclusion-exclusion)", sum(w for _, w, _, _ in cols), union, 1e-7)

print("overlap of a position obstacle with a state constraint (s >= b), 3D Gaussian (p, s)")


def random_3d():
    Lm = rng.normal(size=(3, 3)) * 0.6
    return rng.normal(size=3), Lm @ Lm.T + 0.05 * np.eye(3)


for t in range(3):
    mu3, S3 = random_3d()
    a = np.array([1.0, 0.0])
    b1 = mu3[0] + rng.uniform(-0.5, 0.5)
    b2 = mu3[2] + rng.uniform(-0.5, 0.5)
    got = lo.overlap_moments(lambda m_, S_: lo.halfplane_moments(m_, S_, a, b1), mu3, S3, b2)
    # exact reference: the region is a quadrant in (a'p, s) -> rect_moments, then lift to 3D
    T = np.array([[a[0], a[1], 0.0], [0.0, 0.0, 1.0]])
    w, mz, Cz = lo.rect_moments(T @ mu3, T @ S3 @ T.T, [b1, b2], [math.inf, math.inf])
    m3, C3 = lo.lift(mu3, S3, T, mz, Cz)
    compare(f"half plane x constraint #{t} (exact ref)", got, (w, m3, C3), tol=1e-8)


def mc_overlap(mu3, S3, inside, b, nsamp=4_000_000):
    x = rng.multivariate_normal(mu3, S3, size=nsamp)
    sel = inside(x[:, :2]) & (x[:, 2] >= b)
    xs = x[sel]
    return sel.mean(), xs.mean(0), np.cov(xs.T)


for t in range(2):
    mu3, S3 = random_3d()
    c, half, R = mu3[:2] + rng.normal(size=2) * 0.5, rng.uniform(0.4, 1.0, size=2), lo.rot(rng.uniform(0, 3))
    b = mu3[2] + rng.uniform(-0.5, 0.5)
    got = lo.overlap_moments(lambda m_, S_: lo.box_moments(m_, S_, c, R, half), mu3, S3, b)
    ref = mc_overlap(mu3, S3, lambda p: np.all(np.abs((p - c) @ R) <= half, axis=1), b)
    check(f"box x constraint #{t} mass (MC 4e6)", got[0], ref[0], 1e-3)
    check(f"box x constraint #{t} mean (MC 4e6)", got[1], ref[1], 1e-2)
    check(f"box x constraint #{t} cov (MC 4e6)", got[2], ref[2], 1e-2)
mu3, S3 = random_3d()
c, r, R = mu3[:2] + 0.3, np.array([0.8, 0.5]), lo.rot(0.7)
A = R @ np.diag(1 / r ** 2) @ R.T
b = mu3[2]
got = lo.overlap_moments(lambda m_, S_: lo.ellipse_moments(m_, S_, c, A), mu3, S3, b)
ref = mc_overlap(mu3, S3, lambda p: np.einsum("ni,ij,nj->n", p - c, A, p - c) <= 1, b)
check("ellipse x constraint mass (MC 4e6)", got[0], ref[0], 1e-3)
check("ellipse x constraint mean (MC 4e6)", got[1], ref[1], 1e-2)
check("ellipse x constraint cov (MC 4e6)", got[2], ref[2], 1e-2)

print("truncate_stage with the battery model: conservation, and exact union by Monte Carlo")
omap_b = DD.default_map()
mean8 = np.array([-7.0, -9.0, -1.6, 0.052, -7.0, -9.0, -1.6, 0.052])  # near a corner, battery low
Lm = rng.normal(size=(8, 8)) * 0.15
Lm[3, :] *= 0.02
Lm[7, :] *= 0.02  # the battery in a realistic range (sigma about 0.003-0.005)
S8 = Lm @ Lm.T + 1e-6 * np.eye(8)
wf, mf, Cf, cols = lo.truncate_stage(mean8, S8, omap_b, DD, cutoff=8)
tot0 = wf + sum(w for _, w, _, _ in cols)
tot1 = wf * mf + sum(w * m for _, w, m, _ in cols)
tot2 = wf * (Cf + np.outer(mf, mf)) + sum(w * (C + np.outer(m, m)) for _, w, m, C in cols)
check("mass", tot0, 1.0, 1e-12)
check("first moment", tot1, mean8, 1e-10)
check("second moment", tot2, S8 + np.outer(mean8, mean8), 1e-9)
x = rng.multivariate_normal(mean8, S8, size=4_000_000)
p = x[:, :2]
hit = np.zeros(len(x), bool)
for i in range(omap_b.n_hp):
    hit |= p @ omap_b.hp_a[i] >= omap_b.hp_b[i]
for i in range(omap_b.n_box):
    hit |= np.all(np.abs((p - omap_b.box_c[i]) @ omap_b.box_R[i]) <= omap_b.box_half[i], axis=1)
bat = (x[:, 3] <= DD.BATT_MIN) & ~hit
p_bat = dict((k, w) for k, w, _, _ in cols).get(("state", 0), 0.0)
check("P(any collision or battery empty) vs MC", 1 - wf, (hit | bat).mean(), 1e-3)
check("P(battery empty, in free space) vs MC", p_bat, bat.mean(), 1e-3)

print("initial distribution (noisy start, chaining)")
px, pu, dt0, _ = CAR.default_plan()
ref = lo.compute_collision_outcomes(CAR, px, pu, omap, dt0)
r4 = lo.compute_collision_outcomes(CAR, px, pu, omap, dt0, init=(px[0], CAR.P0))
C8 = np.zeros((8, 8))
C8[:4, :4] = CAR.P0
r8 = lo.compute_collision_outcomes(CAR, px, pu, omap, dt0, init=(np.r_[px[0], px[0]], C8))
check("init = (x*_0, P0) reproduces the default", r4["p_collision"], ref["p_collision"], 1e-14)
check("init as 2*XDIM joint reproduces the default", r8["p_collision"], ref["p_collision"], 1e-14)
# noisy start "believes it is at m, true state N(m, C)": estimate = m exactly, true ~ N(m, C)
# (note: a larger initial covariance does NOT always raise P(collision): it also raises the
# Kalman gains for a while; on carPath1 4*P0 gives 0.6797 < 0.6851, and a Monte Carlo of the
# same linear model agrees: 0.7090 < 0.7132)
m0 = px[0] + np.array([0.1, -0.05, 0.02, 0.0])
m8, C8b = lo.initial_distribution(CAR, px[0], (m0, 4 * CAR.P0))
check("noisy start: mean = [m; m]", m8, np.r_[m0, m0], 0)
check("noisy start: cov = [[C, 0], [0, 0]]", C8b, np.block([[4 * CAR.P0, np.zeros((4, 4))], [np.zeros((4, 8))]]), 0)
# chaining: the end outcome of the diffdrive plan as the start of a short plan from there
dpx, dpu, ddt, _ = DD.default_plan()
first = lo.compute_collision_outcomes(DD, dpx, dpu, omap_b, ddt)
end = first["survival"]
x0 = end["mean"][4:]  # the next plan starts where the robot believes it is
nx = [x0]
for _ in range(20):
    nx.append(DD.f(nx[-1], [0.3, 0.0], np.zeros(DD.MDIM), ddt))
nu = np.array([[0.3, 0.0]] * 20 + [[0.0, 0.0]])
second = lo.compute_collision_outcomes(DD, np.array(nx), nu, omap_b, ddt, init=(end["mean"], end["cov"]))
check("chained action: probabilities add up to 1", second["p_collision"] + second["survival"]["probability"], 1.0, 1e-12)
check("chained action: starts from the previous end distribution", second["history"][0][1], 1.0, 0)

print("map: save / load round trip and validation")
with tempfile.TemporaryDirectory() as d:
    fn = os.path.join(d, "m.json")
    omap.save(fn)
    m2 = lo.ObstacleMap.load(fn)
    check("round trip", np.r_[m2.box_c.ravel(), m2.box_half.ravel(), m2.hp_b],
          np.r_[omap.box_c.ravel(), omap.box_half.ravel(), omap.hp_b], 0)
for bad, what in [
    (lo.ObstacleMap([], [{"center": [0, 0], "size": [2, 2]}, {"center": [1.5, 0], "size": [2, 2]}]), "overlapping boxes"),
    (lo.ObstacleMap([{"a": [1, 0], "b": 1.0}], [{"center": [0.5, 0], "size": [2, 2]}]), "box across a wall"),
    (lo.ObstacleMap([], [{"center": [0, 0], "size": [2, 2]}], [{"center": [1.5, 0], "semi_axes": [1, 1]}]), "ellipse on a box"),
]:
    try:
        bad.validate()
        print(f"  FAIL {what} not detected")
        FAILS.append(what)
    except ValueError:
        print(f"  ok   {what} detected")

print()
print("ALL TESTS PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
