#!/usr/bin/env python3
"""
Python port of computeLQGMPTruncate() from ProbCollision/LQGMP/probcol.cpp.

Patil, van den Berg, Alterovitz, "Estimating Probability of Collision for Safe Motion
Planning under Gaussian Motion and Sensing Uncertainty", ICRA 2012.

Given a nominal plan (states x*_k and controls u*_k), executed with LQR feedback and a
Kalman filter, the method propagates the joint Gaussian of (true state deviation,
estimated state deviation) along the plan. At every stage it truncates that Gaussian
against a local convex region of free space, so that the next stage's distribution is
conditioned on the previous stages being collision free. The probability of collision is
1 - prod_k p_k.

The script is self-contained: the car-like robot model, the noise parameters, the
environment (the same free-space polygon used by the C++ BSP tree) and the paper's plan
carPath1.txt (Fig. 3a) are all defined below. Only numpy is needed. The Monte Carlo ground
truth, the LQG-MP and Boole baselines and the RRT planner are not ported.

FIXED VARIANT of lqgmp_truncate.py. Three issues of KNOWN_ISSUES.md are corrected
(marked "FIXED #n"); everything else is identical:
  #2  the last stage of the plan is tested too;
  #3  no relinearization during truncation: the Jacobians stay the nominal ones, consistent
      with the gains L and K computed by preprocess();
  #4  the measurement Jacobian H_k, W_k is taken at x*_k (z_k is measured at stage k).
Issue #1 (product of cdfs instead of Boole's bound) is kept.

Usage:
    python3 lqgmp_truncate_fixed.py
    python3 lqgmp_truncate_fixed.py --path ../ProbCollision/LQGMP/carPath6.txt --dt 0.3
"""

import argparse
import math
import time
from collections import deque

import numpy as np

# =============================================================================
# INPUTS OF THE METHOD
#
# Besides the inference code, the estimator needs:
#   1. dimensions                                     (SDIM, XDIM, UDIM, ZDIM)
#   2. robot (motion) model and its Jacobians         (f, dfdx, dfdu, dfdm)
#   3. sensor model and its Jacobians                 (h, dhdx, dhdn)
#   4. noise covariances                              (P0, M_NOISE, N_NOISE)
#   5. controller weights of the LQR                  (C_COST, D_COST)
#   6. the nominal plan and its time step             (path_x, path_u, dt)
#   7. the map                                        (ENV_VERTICES, ENV_EDGES)
# To use another robot or map, change these and keep the inference code.
# =============================================================================

# -----------------------------------------------------------------------------
# 1. Dimensions (car2D.h)
# The code assumes that the FIRST SDIM entries of the state are the position: only x[:SDIM]
# is checked against the map. The convex-region query is 2D only.

SDIM = 2  # position (x, y): the part of the state that can collide
XDIM = 4  # state x = (x, y, theta, v): position, heading, speed
UDIM = 2  # control u = (a, phi): acceleration, steering angle
ZDIM = 3  # measurement z = (beacon 1 signal, beacon 2 signal, speed)

# -----------------------------------------------------------------------------
# Problem data (car2D.h: initMatrices(), initEnvironment())

# 2. robot model parameters (see f below)
CAR_L = 1.0  # wheel base (distance between the axles)

# 6. time step. It must be the one the plan was generated with: carPath1.txt uses 0.2,
# carPath6.txt uses 0.3. A plan run with the wrong dt gives meaningless results.
DT_DEFAULT = 0.2

# 3. sensor model parameters (see h below): positions of the two beacons
B1X, B1Y = -7.5, 4.5
B2X, B2Y = 4.5, -7.5

# 5. LQR weights. The robot follows the plan with feedback u_k = u*_k + L_k xhat_k, where
# xhat_k is the estimated deviation from the plan. The gains L_k minimise
#     sum_k  dx_k' C dx_k + du_k' D du_k
# and are computed by preprocess() with a backward Riccati recursion.
# C larger than D: tight tracking with strong corrections; D larger: softer, more drift.
C_COST = np.eye(XDIM)  # cost on the state deviation
D_COST = np.eye(UDIM)  # cost on the control deviation

# 4. noise covariances. They set how wide the distributions get, hence the collision
# probability. The Kalman gains K_k follow from A, H, P0, M, N (no other input needed).
P0 = np.eye(XDIM) * 0.075**2  # covariance of the initial state estimate error
M_NOISE = np.eye(UDIM) * 0.015**2  # motion noise  m ~ N(0, M), added to the controls
N_NOISE = np.eye(ZDIM) * 0.01**2  # sensor noise  n ~ N(0, N), added to the measurements

# 7. The map: free-space boundary as directed line segments (edges), the same as the BSP
# tree in initEnvironment(). (The C++ also has the map as boxes, world.addBox, used only by
# Monte Carlo, LQG-MP and RRT; it is not needed here.)
#
# * Orientation convention: free space is on the LEFT of every directed edge, so the outer
#   boundary goes counter-clockwise and every obstacle inside it goes clockwise.
#   For an edge p0 -> p1, n = left unit normal of (p1 - p0), the line is n.p = d, and the
#   free side is n.p >= d.
# * Obstacles touching the outer walls (the four notches) are cut into the outer boundary
#   (that is why it has 20 corners); only the free-floating central block is its own loop.
# * BSPTree builds a binary space partition of the edges once. At every stage query(mean, S)
#   scales the position Gaussian so that its 3-sigma ellipse becomes the unit circle, keeps
#   the walls within 3 sigma, and returns them as half planes a'p <= b (a = -n, b = -d).
#   When the closest point is a corner it returns one half plane through the corner,
#   perpendicular to the line from the mean to the corner. These half planes form the local
#   convex region the Gaussian is truncated against.
#
# Layout: an outer polygon (vertices 0..19, closed) and an inner obstacle (vertices 20..23,
# closed). Edges are built in this order; the order matters (it fixes the edge ids used by
# the tie-breaking in the convex-region query, exactly as in the C++ code).
ENV_VERTICES = [
    (-9.5, -9.5), (-5.5, -9.5), (-5.5, -7.5), (-0.5, -7.5), (-0.5, -9.5),
    (9.5, -9.5), (9.5, -5.5), (4.0, -5.5), (4.0, -0.5), (9.5, -0.5),
    (9.5, 9.5), (-0.5, 9.5), (-0.5, 4.0), (-5.5, 4.0), (-5.5, 9.5),
    (-9.5, 9.5), (-9.5, -0.5), (-7.5, -0.5), (-7.5, -5.5), (-9.5, -5.5),
    (-5.5, -5.5), (-5.5, -0.5), (-0.5, -0.5), (-0.5, -5.5),
]
ENV_EDGES = ([(i, i + 1) for i in range(19)] + [(19, 0)]
             + [(i, i + 1) for i in range(20, 23)] + [(23, 20)])

# =============================================================================
# 2. Robot model and 3. sensor model, with their Jacobians (car2D.h).
# dt is a parameter instead of a global.
#
# Robot: car with wheel base CAR_L, noise m = (m_a, m_phi) added to the controls:
#     x' = x + dt v cos(theta)          theta' = theta + dt v tan(phi + m_phi) / L
#     y' = y + dt v sin(theta)          v'     = v + dt (a + m_a)
# Sensor: two beacons whose signal decays with distance, plus a speedometer:
#     z1 = 1/(|p - b1|^2 + 1) + n1,   z2 = 1/(|p - b2|^2 + 1) + n2,   z3 = v + n3
#   Nothing measures theta: the filter infers it from the motion. H depends on the position,
#   so the robot is localised much better near a beacon.
#
# The estimator only uses the Jacobians, taken along the nominal plan; f and h are kept
# for reference (and for generating or simulating plans):
#     A = df/dx (XDIM x XDIM)   B = df/du (XDIM x UDIM)   V = df/dm (XDIM x UDIM)
#     H = dh/dx (ZDIM x XDIM)   W = dh/dn (ZDIM x ZDIM)
# giving the linear model of the deviation from the plan
#     dx_{k+1} = A dx_k + B du_k + V m_k,      dz_k = H dx_k + W n_k
#
# 6. The plan: path_x (l x XDIM) and path_u (l x UDIM), one row per stage; u[k] is applied
# at stage k to reach k+1 (the last control is unused). It must satisfy x[k+1] = f(x[k], u[k], 0)
# with the same dt. File format (carPath*.txt): the length, then x[4] u[2] per stage.


def f(x, u, m, dt):
    """Stochastic dynamics x_{k+1} = f(x_k, u_k, m_k) (not needed by the estimator, kept for reference)."""
    x_new = x.copy()
    x_new[0] += dt * x[3] * math.cos(x[2])
    x_new[1] += dt * x[3] * math.sin(x[2])
    x_new[2] += dt * x[3] * math.tan(u[1] + m[1]) / CAR_L
    x_new[3] += dt * (u[0] + m[0])
    return x_new


def dfdx(x, u, dt):
    return np.array([
        [1.0, 0.0, -dt * x[3] * math.sin(x[2]), dt * math.cos(x[2])],
        [0.0, 1.0, dt * x[3] * math.cos(x[2]), dt * math.sin(x[2])],
        [0.0, 0.0, 1.0, dt * math.tan(u[1]) / CAR_L],
        [0.0, 0.0, 0.0, 1.0],
    ])


def dfdu(x, u, dt):
    return np.array([
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, dt * x[3] * (1.0 + math.tan(u[1]) ** 2) / CAR_L],
        [dt, 0.0],
    ])


def dfdm(x, u, dt):
    return dfdu(x, u, dt)  # the noise enters like the control


def h(x, n):
    """Measurement model: two beacon signals decaying with distance, plus the speed (reference only)."""
    return np.array([
        1.0 / ((x[0] - B1X) ** 2 + (x[1] - B1Y) ** 2 + 1.0) + n[0],
        1.0 / ((x[0] - B2X) ** 2 + (x[1] - B2Y) ** 2 + 1.0) + n[1],
        x[3] + n[2],
    ])


def dhdx(x, u):
    b1 = 1.0 / ((x[0] - B1X) ** 2 + (x[1] - B1Y) ** 2 + 1.0) ** 2
    b2 = 1.0 / ((x[0] - B2X) ** 2 + (x[1] - B2Y) ** 2 + 1.0) ** 2
    return np.array([
        [-2.0 * (x[0] - B1X) * b1, -2.0 * (x[1] - B1Y) * b1, 0.0, 0.0],
        [-2.0 * (x[0] - B2X) * b2, -2.0 * (x[1] - B2Y) * b2, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def dhdn(x, u):
    return np.eye(ZDIM)


# =============================================================================
# 1D Gaussian helpers (common.h)


def pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def cdf(x):
    # the C++ code uses the regularized incomplete gamma function; erfc gives the same value
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def truncate(b, mean, var):
    """Mean and variance of N(mean, var) truncated from above at b (keep y <= b)."""
    stddev = math.sqrt(var)
    y = (b - mean) / stddev  # standard deviations from the mean to the wall
    z = pdf(y) / cdf(y)  # inverse Mills ratio
    return mean - z * stddev, var * (1.0 - z * (y + z))


# =============================================================================
# BSP tree of the free-space boundary and the local convex region query (bsp2D.cpp).
# Ported line by line: the query result (which constraints, in which order) depends on
# the tree layout and on the edge ids, so they are reproduced exactly.

DEPS = 1e-8
FRONT, BACK, INTERSECTING, COINCIDENT = range(4)


def _normal(v1, v2):
    n = np.array([-(v2[1] - v1[1]), v2[0] - v1[0]])
    return n / np.linalg.norm(n)


def _dist_sq_point_segment(p1, p2, x):
    r = np.dot(x - p1, p2 - p1) / np.dot(p2 - p1, p2 - p1)
    if r < 0:
        return float(np.dot(x - p1, x - p1))
    if r > 1:
        return float(np.dot(x - p2, x - p2))
    q = x - (p1 + r * (p2 - p1))
    return float(np.dot(q, q))


class Edge:
    """
    Directed edge v0 -> v1 with the line n.p = d, n = left normal of the direction.
    Free space is on the left (n.p >= d); query() returns it as the half plane -n.p <= -d.
    """

    def __init__(self, tree, v0, v1):
        self.v0, self.v1 = v0, v1
        p0, p1 = tree.vertices[v0], tree.vertices[v1]
        self.dv = (p1 - p0) / np.linalg.norm(p1 - p0)
        self.mid = 0.5 * (p0 + p1)
        self.n = _normal(p0, p1)
        self.d = float(np.dot(p1, self.n))


class Node:
    def __init__(self):
        self.front = None
        self.back = None
        self.edges = []  # edge ids
        self.split_edge = -1

    def is_leaf(self):
        return self.front is None and self.back is None


class BSPTree:
    def __init__(self, vertices, edge_list):
        self.vertices = [np.array(v, dtype=float) for v in vertices]
        self.edges = []
        self.root = Node()
        for v0, v1 in edge_list:
            self.root.edges.append(self._add_edge(Edge(self, v0, v1)))
        self._build(self.root)

    def _add_vertex(self, p):
        self.vertices.append(np.asarray(p, dtype=float))
        return len(self.vertices) - 1

    def _add_edge(self, e):
        self.edges.append(e)
        return len(self.edges) - 1

    def _check_against_line(self, e, n, d):
        d0 = float(np.dot(self.vertices[e.v0], n) - d)
        d1 = float(np.dot(self.vertices[e.v1], n) - d)
        m, M = min(d0, d1), max(d0, d1)
        if m >= -DEPS and M <= DEPS:
            return COINCIDENT
        if m > DEPS and M > DEPS:
            return FRONT
        if m < -DEPS and M < -DEPS:
            return BACK
        return INTERSECTING

    def _select_optimal_split(self, node):
        ne = len(node.edges)
        optimal, min_front, min_back = 0, ne, ne
        flag = False
        for i in range(ne):
            front_size = back_size = 0
            ei = self.edges[node.edges[i]]
            for j in range(ne):
                if i == j:
                    continue
                ej = self.edges[node.edges[j]]
                val = self._check_against_line(ej, ei.n, ei.d)
                if val == FRONT:
                    front_size += 1
                elif val == BACK:
                    back_size += 1
                elif val == INTERSECTING:
                    front_size += 1
                    back_size += 1
                else:
                    if np.dot(ej.dv, ei.n) < DEPS:
                        front_size += 1
                    else:
                        back_size += 1
                flag = ((max(front_size, back_size), min(front_size, back_size))
                        >= (max(min_front, min_back), min(min_front, min_back)))
                if flag:
                    break
            if not flag:
                min_front, min_back, optimal = front_size, back_size, i
        return optimal

    def _split(self, node, n, d):
        node.front, node.back = Node(), Node()
        intersecting = []
        for eid in node.edges:
            if eid == node.split_edge:
                continue
            e = self.edges[eid]
            val = self._check_against_line(e, n, d)
            if val == FRONT:
                node.front.edges.append(eid)
            elif val == BACK:
                node.back.edges.append(eid)
            elif val == INTERSECTING:
                intersecting.append(eid)
            else:
                (node.front if np.dot(e.dv, n) < DEPS else node.back).edges.append(eid)

        for eid in intersecting:
            e = self.edges[eid]
            d0 = float(np.dot(self.vertices[e.v0], n) - d)
            d1 = float(np.dot(self.vertices[e.v1], n) - d)
            if (abs(d0) < DEPS and d1 <= -DEPS) or (abs(d1) < DEPS and d0 <= -DEPS):
                node.back.edges.append(eid)
            elif (abs(d0) < DEPS and d1 >= DEPS) or (abs(d1) < DEPS and d0 >= DEPS):
                node.front.edges.append(eid)
            else:
                p0, p1 = self.vertices[e.v0], self.vertices[e.v1]
                t = (d - np.dot(n, p0)) / np.dot(n, p1 - p0)
                ic = self._add_vertex(p0 + t * (p1 - p0))
                if d0 >= DEPS and d1 <= -DEPS:
                    ef, eb = Edge(self, e.v0, ic), Edge(self, ic, e.v1)
                else:
                    eb, ef = Edge(self, e.v0, ic), Edge(self, ic, e.v1)
                node.front.edges.append(self._add_edge(ef))
                node.back.edges.append(self._add_edge(eb))

    def _build(self, root):
        stack = [root]  # LIFO, as in the C++ code
        while stack:
            r = stack.pop()
            idx = self._select_optimal_split(r)
            se = self.edges[r.edges[idx]]
            r.split_edge = r.edges[idx]
            self._split(r, se.n, se.d)
            if r.front.edges:
                stack.append(r.front)
            if r.back.edges:
                stack.append(r.back)

    def query(self, x, S):
        """
        Local convex region of free space around the position Gaussian N(x, S).

        Returns a list of (a, b) half planes a.p <= b (free side), from the walls that come
        within 3 standard deviations of x.
        """
        evals, evecs = np.linalg.eigh(S)
        sx = 3.0 * math.sqrt(evals[0])
        sy = 3.0 * math.sqrt(evals[1])
        phi = math.atan2(evecs[1, 0], evecs[0, 0])
        sxinv, syinv = 1.0 / sx, 1.0 / sy
        sphi, cphi = math.sin(phi), math.cos(phi)

        def to_unit(q):  # maps the 3-sigma ellipse to the unit circle
            return np.array([sxinv * (cphi * q[0] + sphi * q[1]),
                             syinv * (-sphi * q[0] + cphi * q[1])])

        p = np.array([x[0], x[1]], dtype=float)
        pt = to_unit(p)
        radius_sq = 1.0

        nbrs = []  # (sqdist, edge id) in insertion order; sorted stably below = std::multimap
        Q = deque([self.root])
        while Q:
            node = Q.popleft()
            if node.is_leaf():
                continue
            e = self.edges[node.split_edge]
            p0t = to_unit(self.vertices[e.v0])
            p1t = to_unit(self.vertices[e.v1])
            sqdist = _dist_sq_point_segment(p0t, p1t, pt)
            n = _normal(p0t, p1t)
            sgndist = float(np.dot(pt, n) - np.dot(p1t, n))
            if sqdist <= radius_sq + DEPS:
                nbrs.append((sqdist, node.split_edge))
            if sgndist * sgndist > radius_sq:
                Q.append(node.front if sgndist > 0 else node.back)
            else:
                Q.append(node.front)
                Q.append(node.back)

        nbrs.sort(key=lambda t: t[0])  # stable, like std::multimap for equal keys

        cvx = []
        # Filter edges in order of increasing distance. This reproduces the C++ iterator
        # logic exactly, including its quirks (an element is skipped after an erase, and
        # after the "corner" case the line of the old first edge is still used).
        i1 = 0
        while i1 < len(nbrs):
            e1 = self.edges[nbrs[i1][1]]
            sgn1 = float(np.dot(p, e1.n) - e1.d)
            i2 = i1 + 1
            while i2 < len(nbrs):
                e2 = self.edges[nbrs[i2][1]]
                sgn2 = float(np.dot(e2.mid, e1.n) - e1.d)
                if abs(nbrs[i2][0] - nbrs[i1][0]) < DEPS:
                    # two edges equally close: the closest point is their shared corner,
                    # use the half plane through the corner perpendicular to (p - corner)
                    ce = self.edges[nbrs[i1][1]]
                    cp = self.vertices[ce.v1] if nbrs[i1][1] < nbrs[i2][1] else self.vertices[ce.v0]
                    nv = (p - cp) / np.linalg.norm(p - cp)
                    a = -nv
                    cvx.append((a, float(np.dot(a, cp))))
                    del nbrs[i2]
                    del nbrs[i1]
                    i1 = i2 = i2 - 1
                elif sgn1 * sgn2 <= 0:
                    del nbrs[i2]
                if i2 < len(nbrs):
                    i2 += 1
            if i1 < len(nbrs):
                i1 += 1

        for _, eid in nbrs:
            e = self.edges[eid]
            cvx.append((-e.n, -e.d))
        return cvx


# =============================================================================
# The estimator (probcol.cpp)


def check_nan(m):
    if np.isnan(m).any():
        raise FloatingPointError("NaN values encountered!")


def lqgmp_truncation(x, S, cvx):
    """
    Truncate the joint Gaussian N(x, S) (dimension 2*XDIM) against the half planes cvx.

    Returns (probability that this stage is collision free, mean shift, covariance shift).
    """
    x_delta = np.zeros(2 * XDIM)
    S_delta = np.zeros((2 * XDIM, 2 * XDIM))
    ps = 1.0
    for a_pos, b in cvx:
        a = np.zeros(2 * XDIM)
        a[:SDIM] = a_pos  # constraint only on the true position
        y_mean = float(a @ x)
        y_var = float(a @ S @ a)
        y_new_mean, y_new_var = truncate(b, y_mean, y_var)
        Lg = (S @ a) / y_var
        x_delta += Lg * (y_new_mean - y_mean)
        S_delta += ((y_new_var / y_var - 1.0) * y_var) * np.outer(Lg, Lg)
        ps *= cdf((b - y_mean) / math.sqrt(y_var))  # KNOWN_ISSUES #1: product, not Boole's bound
    check_nan(x_delta)
    check_nan(S_delta)
    return ps, x_delta, S_delta


def preprocess(path_x, path_u, dt):
    """Jacobians along the nominal plan, LQR gains L[k] and Kalman gains K[k]."""
    l = len(path_x)
    A = [np.zeros((XDIM, XDIM)) for _ in range(l)]
    B = [np.zeros((XDIM, UDIM)) for _ in range(l)]
    V = [np.zeros((XDIM, UDIM)) for _ in range(l)]
    H = [np.zeros((ZDIM, XDIM)) for _ in range(l)]
    W = [np.zeros((ZDIM, ZDIM)) for _ in range(l)]
    L = [np.zeros((UDIM, XDIM)) for _ in range(l)]
    K = [np.zeros((XDIM, ZDIM)) for _ in range(l)]

    # A[k] takes stage k-1 to stage k
    for k in range(1, l):
        x, u = path_x[k - 1], path_u[k - 1]
        A[k], B[k], V[k] = dfdx(x, u, dt), dfdu(x, u, dt), dfdm(x, u, dt)
        # FIXED #4: z_k is measured at stage k, so H_k = dh/dx(x*_k)
        H[k], W[k] = dhdx(path_x[k], path_u[k]), dhdn(path_x[k], path_u[k])

    # LQR: backward Riccati recursion
    S = C_COST.copy()
    for k in range(l - 2, -1, -1):
        Bn, An = B[k + 1], A[k + 1]
        L[k] = -np.linalg.inv(Bn.T @ S @ Bn + D_COST) @ Bn.T @ S @ An
        S = C_COST + An.T @ S @ An + An.T @ S @ Bn @ L[k]

    # Kalman filter: forward recursion
    P = P0.copy()
    for k in range(1, l):
        P = A[k] @ P @ A[k].T + V[k] @ M_NOISE @ V[k].T
        K[k] = P @ H[k].T @ np.linalg.inv(H[k] @ P @ H[k].T + W[k] @ N_NOISE @ W[k].T)
        P = (np.eye(XDIM) - K[k] @ H[k]) @ P

    return A, B, V, H, W, L, K


def compute_lqgmp_truncate(path_x, path_u, btree, dt=DT_DEFAULT, return_details=False):
    """
    Port of computeLQGMPTruncate(): probability that the plan collides.

    path_x: (l, XDIM) nominal states, path_u: (l, UDIM) nominal controls (u[k] drives k -> k+1).
    With return_details=True also returns a dict with the conditional means y[k] and
    covariances R[k] of the joint (true deviation, estimate deviation) and the time in ms.
    """
    t0 = time.perf_counter()
    path_x = np.asarray(path_x, dtype=float)
    path_u = np.asarray(path_u, dtype=float)
    l = len(path_x)

    A, B, V, H, W, L, K = preprocess(path_x, path_u, dt)

    # covariance of the noise vector [m; n]
    Q = np.zeros((UDIM + ZDIM, UDIM + ZDIM))
    Q[:UDIM, :UDIM] = M_NOISE
    Q[UDIM:, UDIM:] = N_NOISE

    y = [np.zeros(2 * XDIM) for _ in range(l)]
    R = [np.zeros((2 * XDIM, 2 * XDIM)) for _ in range(l)]
    R[0][:XDIM, :XDIM] = P0

    ps = 1.0
    for k in range(1, l):  # iteration k tests stage k-1; the last stage is tested after the loop
        # nominal state stacked twice: [x*; x*]
        ykm1 = np.concatenate([path_x[k - 1], path_x[k - 1]])

        # local convex region around the conditional mean position
        mean = ykm1 + y[k - 1]
        cvx = btree.query(mean[:SDIM], R[k - 1][:SDIM, :SDIM])

        # truncate stage k-1 against it
        p, y_delta, R_delta = lqgmp_truncation(mean, R[k - 1], cvx)
        ps *= p

        # FIXED #3: no relinearization, A[k] ... W[k] are the nominal ones from preprocess()

        # closed-loop one-step dynamics of [true deviation; estimate deviation]
        F = np.block([
            [A[k], B[k] @ L[k - 1]],
            [K[k] @ H[k] @ A[k], A[k] + B[k] @ L[k - 1] - K[k] @ H[k] @ A[k]],
        ])
        G = np.block([
            [V[k], np.zeros((XDIM, ZDIM))],
            [K[k] @ H[k] @ V[k], K[k] @ W[k]],
        ])

        # a priori distribution of stage k given stages 0..k-1 collision free
        y[k] = F @ (y[k - 1] + y_delta)
        R[k] = F @ (R[k - 1] + R_delta) @ F.T + G @ Q @ G.T

    # FIXED #2: test the last stage too
    mean = np.concatenate([path_x[l - 1], path_x[l - 1]]) + y[l - 1]
    cvx = btree.query(mean[:SDIM], R[l - 1][:SDIM, :SDIM])
    p, _, _ = lqgmp_truncation(mean, R[l - 1], cvx)
    ps *= p

    pc = 1.0 - ps
    if return_details:
        return pc, {"y": y, "R": R, "time_ms": 1000.0 * (time.perf_counter() - t0)}
    return pc


# =============================================================================
# Plans


def read_path(filename):
    """Read the first plan of a carPath*.txt file: len, then len x (x[4], u[2])."""
    with open(filename) as fh:
        v = fh.read().split()
    n = int(v[0])
    data = np.array([float(s) for s in v[1:1 + 6 * n]]).reshape(n, 6)
    return data[:, :XDIM], data[:, XDIM:]


# carPath1.txt (paper Fig. 3a, dt = 0.2): one row per stage, (x, y, theta, v,   a, phi)
CAR_PATH_1 = np.array([
    (5.5, 7.5, 4.71238898038, 0.1,   0.108355967895, 0.525284608016),
    (5.5, 7.48, 4.72398098514, 0.121671193579,   0.476073488571, -0.582858581479),
    (5.50028207629, 7.45566739622, 4.70793835255, 0.216885891293,   0.230613116855, -0.212822360692),
    (5.50008902125, 7.41229064757, 4.69856476955, 0.263008514664,   0.175557725761, 0.523750580413),
    (5.49936186738, 7.35969397088, 4.72894502475, 0.298120059816,   0.224936674093, -0.427730040157),
    (5.50034896008, 7.30007813028, 4.70176384076, 0.343107394635,   -0.11268959624, -0.377059190906),
    (5.499619861, 7.23146052478, 4.67458927161, 0.320569475387,   0.106707968383, -0.223512615549),
    (5.49719695152, 7.16739242779, 4.66001550351, 0.341911069063,   -0.238914151433, 0.575380196916),
    (5.49361717429, 7.0991039781, 4.70436721538, 0.294128238777,   0.329065828425, -0.423607340975),
    (5.49314529383, 7.04028022301, 4.67784236087, 0.359941404462,   0.420102542192, -0.183579959516),
    (5.49065883673, 6.96833489574, 4.66447626377, 0.4439619129,   0.358699301126, -0.182333562089),
    (5.48640617999, 6.87964441082, 4.64810460078, 0.515701773125,   0.32644123661, -0.401316002373),
    (5.47978043195, 6.77671709561, 4.60433747333, 0.580990020447,   0.0257728812525, -0.325046067502),
    (5.46724947915, 6.66119674513, 4.5651788558, 0.586144596698,   0.0622119815668, -0.54632954919),
    (5.45005445775, 6.545235757, 4.49389589306, 0.598586993011,   -0.250236518448, -0.255103996492),
    (5.42410466005, 6.4283646163, 4.46267529096, 0.548539689322,   -0.0117954039125, -0.0939831598462),
    (5.39699291704, 6.32205946581, 4.4523341271, 0.546180608539,   -0.283501693777, 0.446042494664),
    (5.36890464405, 6.21649631311, 4.50456902663, 0.489480269784,   0.154866176336, -0.0313756583113),
    (5.34870602011, 6.12070668439, 4.50149646518, 0.520453505051,   -0.316003906369, -0.0507906951579),
    (5.32691643011, 6.01892216787, 4.49620507528, 0.457252723777,   0.386318552202, 0.120253382542),
    (5.30729992924, 5.92960030587, 4.50725563095, 0.534516434217,   0.0616626483963, 0.373415875349),
    (5.28552397394, 5.82493837149, 4.54914014018, 0.546848963897,   0.00920133060701, 0.0854021929437),
    (5.26774868076, 5.71702270754, 4.55850333499, 0.548689230018,   0.292229987487, 0.341488925868),
    (5.25092817254, 5.60858163899, 4.59750559171, 0.607135227515,   0.128894924772, 0.448055905893),
    (5.23700888752, 5.48795502135, 4.65587066428, 0.63291421247,   -0.101916562395, -0.589234383703),
    (5.22985844663, 5.3615742981, 4.57125669639, 0.612530899991,   0.337580492569, -0.728782957186),
    (5.21262620907, 5.24028615306, 4.46189197878, 0.680046998505,   0.0487533188879, -0.756059885496),
    (5.17891145378, 5.10852169624, 4.33363784137, 0.689797662282,   0.0170140690329, -0.638467082077),
    (5.12789948085, 4.9803397505, 4.23124926326, 0.693200476089,   0.308343760491, -0.54206303492),
    (5.06373825909, 4.85743973575, 4.14775501063, 0.754869228187,   -0.262169255654, -0.226436855666),
    (4.98295115255, 4.7298993677, 4.11297244941, 0.702435377056,   -0.304773094882, 0.0124400050906),
    (4.90369384895, 4.613904117, 4.1147201995, 0.64148075808,   0.29326761681, 0.613587071896),
    (4.83149943589, 4.50784814479, 4.20507553765, 0.700134281442,   -0.124164555803, -0.569483778318),
    (4.76347007489, 4.3854572688, 4.11542467512, 0.675301370281,   -0.0633716849269, -0.137990576698),
    (4.68754804762, 4.27375622403, 4.09666843024, 0.662627033296,   -0.128192999054, -0.257788544796),
    (4.61100841001, 4.16556811339, 4.06172744735, 0.636988433485,   0.0917538987396, 0.702992118115),
    (4.53384198659, 4.064199905, 4.16968631019, 0.655339213233,   0.353419598987, -0.0982496741162),
    (4.46615170897, 3.95196441287, 4.15676734166, 0.72602313303,   0.475676747948, -0.73257008783),
    (4.3895604025, 3.82860252508, 4.02614755818, 0.82115848262,   0.422025208289, -0.732522149467),
    (4.28549763135, 3.70154745905, 3.87842609118, 0.905563524277,   0.267387920774, 0.149304030268),
    (4.15136555714, 3.57984947826, 3.90566968471, 0.959041108432,   0.0196691793573, 0.0551051477905),
    (4.01287594704, 3.44714295317, 3.91625001661, 0.962974944304,   0.490203558458, -0.522839751524),
    (3.87523586965, 3.3124282961, 3.80525007492, 1.061015656,   0.367549668874, 0.361575099791),
    (3.70807401463, 3.18171072607, 3.88550576141, 1.13452558977,   -0.37652211066, 0.0540505038136),
    (3.54111170363, 3.02805683168, 3.89778205457, 1.05922116764,   -0.162892544328, -0.44930230332),
    (3.38700435648, 2.88269898072, 3.79563185475, 1.02664265877,   0.177632984405, -0.66857237378),
    (3.2240488904, 2.75777771742, 3.6334360514, 1.06216925565,   0.342646565142, -0.276292752754),
    (3.03679613877, 2.65745549599, 3.57320153938, 1.13069856868,   0.148274178289, -0.146427728513),
    (2.83139482166, 2.5628538625, 3.53984970692, 1.16035340434,   0.356929227577, -0.686213691211),
    (2.61748637982, 2.47285397677, 3.34978603798, 1.23173924986,   -0.343775749992, -0.486262780872),
    (2.37645818371, 2.42193569061, 3.21956725286, 1.16298409986,   -0.302240058596, 0.607882406748),
    (2.14456810432, 2.40381741978, 3.38140149224, 1.10253608814,   0.358821375164, -0.352322995812),
    (1.93037105427, 2.35144322024, 3.30032908997, 1.17430036317,   0.294671468245, -0.209083168411),
    (1.69846368852, 2.31431873466, 3.25049550547, 1.23323465682,   0.195699942015, 0.0762939040527),
    (1.4532779077, 2.28751124256, 3.26934975901, 1.27237464522,   -0.0859859004486, -0.327778554169),
    (1.20087690985, 2.25508863012, 3.18281691384, 1.25517746513,   0.38293099765, 0.783816197432),
    (0.950054696449, 2.24474280855, 3.4330594015, 1.33176366466,   0.252128666036, 0.119917814004),
    (0.694935809514, 2.16820437462, 3.46515382898, 1.38218939787,   0.332544938505, 0.696616315892),
    (0.432842519662, 2.08031234609, 3.69639979857, 1.44869838557,   -0.465453047273, 0.0570706206564),
    (0.186563200692, 1.9276834578, 3.71295339767, 1.35560777612,   0.358729819636, 0.551938337613),
    (-0.0414950049153, 1.781067113, 3.87990336679, 1.42735374004,   -0.0186315500351, -0.51795003854),
    (-0.252631045736, 1.58893403351, 3.71722985268, 1.42362743004,   0.264519180883, 0.566223969663),
    (-0.491471767179, 1.43393818788, 3.8982167502, 1.47653126621,   -0.428128910184, -0.742109821984),
    (-0.70620595597, 1.23121914248, 3.627430999, 1.39090548418,   -0.251060518204, -0.303234112526),
    (-0.952196991875, 1.10132251861, 3.54039275386, 1.34069338054,   0.421506393628, -0.637508314825),
    (-1.19929418087, 0.997200816677, 3.34178832312, 1.42499465926,   -0.111682485427, 0.2667530186),
    (-1.47860102444, 0.940525616685, 3.41966872095, 1.40265816218,   0.151539658803, 0.606923639497),
    (-1.74835613211, 0.863517963274, 3.61445573315, 1.43296609394,   -0.0538499099704, 0.239332275201),
    (-2.00350089989, 0.732992791258, 3.68438708822, 1.42219611194,   0.364986114078, -0.678879121735),
    (-2.24705727888, 0.58607117445, 3.45489890807, 1.49519333476,   0.285332804346, -0.337174473236),
    (-2.53153867328, 0.493905776552, 3.35006762603, 1.55225989563,   0.348078859828, -0.0747119380874),
    (-2.83526864817, 0.429652109763, 3.32682990421, 1.62187566759,   0.15114291818, 0.702944179753),
    (-3.15409456054, 0.369908785064, 3.60168392983, 1.65210425123,   -0.302087466048, 0.0153163068456),
    (-3.45015559812, 0.223192050147, 3.60674515273, 1.59168675802,   0.344874416334, 0.238133816137),
    (-3.7346706156, 0.0803989331796, 3.68401825344, 1.66066164129,   0.433652760399, -0.756299577309),
    (-4.01912836099, -0.0910527351266, 3.370673693, 1.74739219337,   0.0688955351421, -0.164979874833),
    (-4.35947684537, -0.170413230814, 3.3124879164, 1.76117130039,   0.299584948271, -0.038901981237),
    (-4.70658007703, -0.230315822936, 3.29877838929, 1.82108829005,   -0.0795464949492, -0.0726026501337),
    (-5.06630756392, -0.28733018592, 3.272288662, 1.80517899106,   -0.102008117924, 0.323943485162),
    (-5.424264242, -0.334381904312, 3.39351426911, 1.78477736747,   -0.438077944273, 0.324614622239),
    (-5.76995249372, -0.423358545513, 3.51363645411, 1.69716177862,   -0.0159764397107, 0.445371357588),
    (-6.08616303597, -0.54674905198, 3.67566756457, 1.69396649068,   0.133930478835, 0.54057694568),
    (-6.37777594873, -0.719210085182, 3.87901609467, 1.72075258644,   -0.175679799799, 0.540529007318),
    (-6.6325173483, -0.950611031368, 4.08555766261, 1.68561662648,   0.075304422132, -0.023801397023),
    (-6.83026762789, -1.22364392935, 4.07753214094, 1.70067751091,   0.126911221656, 0.603807645929),
    (-7.0319891554, -1.49750627649, 4.31213761829, 1.72605975524,   -0.11329996643, 0.434393472556),
    (-7.16650094029, -1.81543373815, 4.47229848202, 1.70339976196,   -0.271080660421, -0.388420582838),
    (-7.24751140671, -2.14634178321, 4.33288889787, 1.64918362987,   -0.190694906461, 0.206686250282),
    (-7.36970145608, -2.45271060936, 4.40204925534, 1.61104464858,   -0.283684804834, 0.75706659111),
    (-7.46809831191, -2.75952757948, 4.70649920197, 1.55430768761,   -0.211203344829, -0.0661789095474),
    (-7.4699292069, -3.0703837252, 4.68589663828, 1.51206701865,   -0.300378429518, 0.532475362403),
    (-7.47793990913, -3.37269101159, 4.86409282928, 1.45199133274,   -0.2204504532, -0.721640141161),
    (-7.43405415898, -3.65975406068, 4.60854993427, 1.4079012421,   0.141285439619, 0.704622022443),
    (-7.46324066651, -3.93981759647, 4.84795521472, 1.43615833003,   -0.456785790582, -0.133819939154),
    (-7.42442091283, -4.22441390122, 4.8092867928, 1.34480117191,   -0.475859859004, 0.405438701555),
    (-7.39840001831, -4.4921124644, 4.92472962206, 1.24962920011,   -0.237174596393, -0.616607188739),
    (-7.34572851076, -4.73642504656, 4.74758234875, 1.20219428083,   -0.362758262886, 0.35117247511),
    (-7.33726840419, -4.97671501754, 4.83566899116, 1.12964262825,   0.329828791162, 0.446809508466),
    (-7.30948642965, -5.20092888997, 4.94391725349, 1.19560838649,   -0.0662404248177, -0.134586952955),
    (-7.25461630584, -5.43367004677, 4.91153886215, 1.18236030152,   -0.307031464583, 0.0670418000739),
    (-7.20783359883, -5.66546826426, 4.92741616927, 1.12095400861,   -0.000320444349498, -0.484776691632),
    (-7.1599971127, -5.8844960848, 4.80933546322, 1.12088991974,   -0.0389263588366, 0.153810236351),
    (-7.13829787342, -6.10762141169, 4.8440908413, 1.11310464797,   0.133564256722, 0.648246508044),
    (-7.10906296914, -6.3283144081, 5.01271311112, 1.13981749931,   0.477416302988, -0.707306570748),
    (-7.0416245623, -6.54607441029, 4.81783710797, 1.23530075991,   0.40911587878, -0.672743011325),
    (-7.01562078513, -6.79176226565, 4.62099721457, 1.31712393567,   0.130970183416, -0.552225967788),
    (-7.03966214155, -7.05408769647, 4.45868220804, 1.34331797235,   0.0483870967742, -0.53501609562),
    (-7.10709503512, -7.31415101926, 4.29945199978, 1.35299539171,   0, 0),
])

# =============================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", help="plan file (default: the embedded carPath1.txt)")
    ap.add_argument("--dt", type=float, default=DT_DEFAULT, help="time step (0.2 for carPath1, 0.3 for carPath6)")
    args = ap.parse_args()

    if args.path:
        path_x, path_u = read_path(args.path)
        name = args.path
    else:
        path_x, path_u = CAR_PATH_1[:, :XDIM], CAR_PATH_1[:, XDIM:]
        name = "carPath1 (embedded)"

    btree = BSPTree(ENV_VERTICES, ENV_EDGES)
    pc, det = compute_lqgmp_truncate(path_x, path_u, btree, dt=args.dt, return_details=True)

    print(f"Plan: {name} ({len(path_x)} stages, dt = {args.dt})")
    print(f"  Truncation, fixed #2-#4 : {pc:.6f}   [{det['time_ms']:.2f} ms]")
    print("  Reference (C++ / paper):   carPath1 0.688737 (68.9 %), carPath6 dt 0.3 0.447808 (44.8 %)")


if __name__ == "__main__":
    main()
