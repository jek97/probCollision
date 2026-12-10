"""
Robot model: differential-drive robot with GPS, magnetometer, IMU + wheel odometry, and a
battery in the state.

This file follows the robot model interface read by lqgmp_obstacles.py (see "ROBOT MODEL
INTERFACE" there).

STATE, CONTROL, NOISE
---------------------
    x = (x, y, theta, batt)   position, heading, battery state of charge (0..1)
    u = (v, omega)            commanded linear and angular speed
    m = (m_v, m_w, m_P)       speed errors and battery power error

Kinematic ("simpler") model: the robot is controlled on its position and orientation through
the commanded speeds (no wheel speeds, no accelerations in the state):
    x'     = x + dt (v + m_v) cos(theta)
    y'     = y + dt (v + m_v) sin(theta)
    theta' = theta + dt (omega + m_w)
    batt'  = batt - dt (P(v + m_v, omega + m_w) + m_P) / BATT_CAPACITY
with the power draw P(v, omega) = P_IDLE + K_V v^2 + K_W omega^2 (W). Squares, not absolute
values, so that P is differentiable. If the controller commands wheel speeds (v_r, v_l)
instead, use v = (v_r + v_l)/2, omega = (v_r - v_l)/b (b = track width): a constant linear
map, so B and V just get multiplied by it.

IMU AND WHEEL ODOMETRY: PART OF THE PREDICTION, NOT MEASUREMENTS
-----------------------------------------------------------------
The accelerometer measures the actual acceleration, which contains the motion noise itself;
the framework assumes motion noise and sensor noise are independent, so it cannot be a
measurement row. As in most practical robot filters, the IMU (gyro + accelerometer) and the
wheel odometry are used for dead reckoning in the PREDICTION step: the speeds the robot
actually moves with are the ones they measure, and their errors are the motion noise m_v,
m_w (covariance M_NOISE). GPS, magnetometer and the battery gauge are the corrections (z).
So: tune M_NOISE to the dead-reckoning accuracy of your IMU + odometry fusion.

Gyro bias (NOT included yet): a real gyro has a slowly drifting bias b_g that makes heading
errors grow without bound when nothing measures the heading (no magnetometer, no GPS while
moving). To include it, add b_g to the state with a random walk, b_g' = b_g + m_b, and let it
enter the heading prediction: theta' = theta + dt (omega + m_w - b_g). The filter then
estimates the bias from GPS / magnetometer and is not overconfident during outages.

SENSORS (z)
-----------
    z1 = x + dx cos(theta) - dy sin(theta) + n1     GPS antenna at (dx, dy) in the robot frame
    z2 = y + dx sin(theta) + dy cos(theta) + n2
    z3 = theta + n3                                  magnetometer (compass) heading
    z4 = batt + n4                                   battery gauge (state of charge)
* GPS offset: with the antenna off the robot centre, the GPS position depends on the heading,
  so H couples theta to the GPS rows (this also makes theta observable from GPS when turning).
* Magnetometer: measures the heading directly. The angle is used as is: fine because the
  estimator works with small deviations from the nominal heading (no wrap-around at +-pi).
  Indoors or near steel it is disturbed: raise SIGMA_MAG or drop the row.
* GPS degradation ("degraded rather than lost"): the GPS standard deviation depends on the
  position, through the sensor zones of the map (ObstacleMap.zones). Each zone has a
  "gps_sigma" inside it and a "transition" width (m) over which the value blends back to
  SIGMA_GPS outside. A zone can also degrade the magnetometer ("mag_sigma"), e.g. near the
  steel of a bridge. meas_noise_cov() evaluates it at the nominal state of each stage: the
  Kalman gains are computed along the nominal plan, so zone membership follows the nominal
  position, not the actual one (the same linearisation assumption as the rest of the method).

BATTERY
-------
* The LQR does not control the battery: its weight in C_COST is 0. The controller then
  ignores the battery estimate entirely (its gains have zero battery columns); the battery
  state is still propagated and filtered.
* "Battery empty" (batt <= BATT_MIN) is an obstacle in state space (STATE_CONSTRAINTS): an
  absorbing outcome with its probability, state and expected time, like a collision. Its
  overlap with the position obstacles (collision and empty battery at the same stage) is
  subtracted exactly, and the overlap is assigned to the collision outcome.
* Gaussian fit: the charge is modelled as Gaussian; consumption builds up nearly linearly
  over time, so this is a reasonable fit. Effects of low charge on the dynamics (lower top
  speed) are ignored.
"""

import math

import numpy as np

NAME = "differential drive + battery, GPS (offset, degraded zones), magnetometer, battery gauge"

# --- dimensions ---------------------------------------------------------------------------
SDIM = 2  # position (x, y): the FIRST SDIM state entries are checked against the map
XDIM = 4  # state x = (x, y, theta, batt)
UDIM = 2  # control u = (v, omega)
MDIM = 3  # motion noise m = (m_v, m_w, m_P)
ZDIM = 4  # measurement z = (GPS x, GPS y, magnetometer heading, battery gauge)
STATE_NAMES = ["x", "y", "theta", "batt"]

DT_DEFAULT = 0.2

# --- battery ------------------------------------------------------------------------------
BATT_CAPACITY = 50.0 * 3600.0  # battery capacity, J (50 Wh)
P_IDLE = 20.0  # W, electronics and sensors
K_V = 40.0  # W / (m/s)^2
K_W = 10.0  # W / (rad/s)^2
BATT_MIN = 0.05  # state of charge at which the robot stops ("battery empty")
BATT_START = 0.06  # nominal state of charge at the start of the default plan (low on purpose)

# --- sensors ------------------------------------------------------------------------------
GPS_OFFSET = (0.3, 0.0)  # antenna position in the robot frame (dx forward, dy left), m
SIGMA_GPS = 0.5  # m, open sky; degraded inside the map's sensor zones ("gps_sigma")
SIGMA_MAG = 0.05  # rad (about 3 deg); degraded inside sensor zones ("mag_sigma")
SIGMA_BAT = 0.005  # state of charge

# --- noise and controller -----------------------------------------------------------------
P0 = np.diag([0.05**2, 0.05**2, 0.02**2, 0.002**2])  # initial estimate error (x, y, theta, batt)
M_NOISE = np.diag([0.15**2, 0.25**2, 5.0**2])  # (m/s)^2, (rad/s)^2, W^2: dead-reckoning + power errors
C_COST = np.diag([1.0, 1.0, 1.0, 0.0])  # track position and heading; battery NOT controlled
D_COST = np.eye(UDIM)

# --- obstacles in state space: a'x >= b on the TRUE state ---------------------------------
STATE_CONSTRAINTS = [
    {"name": "battery_empty", "a": [0.0, 0.0, 0.0, -1.0], "b": -BATT_MIN},  # batt <= BATT_MIN
]


# --- motion model -------------------------------------------------------------------------
def power(v, w):
    return P_IDLE + K_V * v * v + K_W * w * w


def f(x, u, m, dt):
    v, w = u[0] + m[0], u[1] + m[1]
    return np.array([
        x[0] + dt * v * math.cos(x[2]),
        x[1] + dt * v * math.sin(x[2]),
        x[2] + dt * w,
        x[3] - dt * (power(v, w) + m[2]) / BATT_CAPACITY,
    ])


def dfdx(x, u, dt):
    v = u[0]
    return np.array([
        [1.0, 0.0, -dt * v * math.sin(x[2]), 0.0],
        [0.0, 1.0, dt * v * math.cos(x[2]), 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def dfdu(x, u, dt):
    v, w = u[0], u[1]
    return np.array([
        [dt * math.cos(x[2]), 0.0],
        [dt * math.sin(x[2]), 0.0],
        [0.0, dt],
        [-dt * 2.0 * K_V * v / BATT_CAPACITY, -dt * 2.0 * K_W * w / BATT_CAPACITY],
    ])


def dfdm(x, u, dt):
    J = np.zeros((XDIM, MDIM))
    J[:, :2] = dfdu(x, u, dt)  # speed errors act like the controls
    J[3, 2] = -dt / BATT_CAPACITY  # power error
    return J


# --- sensor model -------------------------------------------------------------------------
def h(x, n):
    dx, dy = GPS_OFFSET
    c, s = math.cos(x[2]), math.sin(x[2])
    return np.array([
        x[0] + dx * c - dy * s + n[0],
        x[1] + dx * s + dy * c + n[1],
        x[2] + n[2],
        x[3] + n[3],
    ])


def dhdx(x):
    dx, dy = GPS_OFFSET
    c, s = math.cos(x[2]), math.sin(x[2])
    return np.array([
        [1.0, 0.0, -dx * s - dy * c, 0.0],
        [0.0, 1.0, dx * c - dy * s, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def dhdn(x):
    return np.eye(ZDIM)


def zone_sigma(p, omap, key, base):
    """Standard deviation of a sensor at position p: `base`, raised inside the map's sensor
    zones that define `key` (e.g. "gps_sigma"), blended linearly over each zone's
    "transition" width; the largest value wins where zones overlap."""
    sig = base
    if omap is not None:
        for zone, w in omap.zone_weights(p):
            if key in zone:
                sig = max(sig, base + (zone[key] - base) * w)
    return sig


def meas_noise_cov(x, omap):
    """Sensor noise covariance at state x: GPS and magnetometer degraded inside the map's
    sensor zones ("gps_sigma", "mag_sigma"); battery gauge constant."""
    sg = zone_sigma(x[:2], omap, "gps_sigma", SIGMA_GPS)
    sm = zone_sigma(x[:2], omap, "mag_sigma", SIGMA_MAG)
    return np.diag([sg**2, sg**2, sm**2, SIGMA_BAT**2])


# --- default map and plan -----------------------------------------------------------------
def default_map():
    """The car environment, plus a zone with degraded GPS and magnetometer (e.g. under a
    steel bridge) over the narrow corridor between the left notch and the central block."""
    from lqgmp_obstacles import ObstacleMap, build_car_map
    d = build_car_map().to_dict()
    d["sensor_zones"] = [
        {"name": "bridge", "center": [-6.5, -3.0], "size": [2.0, 5.0], "angle": 0.0,
         "gps_sigma": 5.0, "mag_sigma": 0.5, "transition": 1.0},
    ]
    m = ObstacleMap(d["halfplanes"], d["boxes"], d["ellipses"], d["sensor_zones"])
    m.validate()
    return m


WAYPOINTS = [(5.5, 7.5), (5.5, 1.75), (-6.5, 1.75), (-6.5, -7.5)]


def default_plan(speed=0.5, lookahead=0.8, w_max=1.0, dt=DT_DEFAULT):
    """
    (path_x, path_u, dt, name): a nominal plan through the car environment, generated by
    pure pursuit along WAYPOINTS with the noise-free model, so x[k+1] = f(x[k], u[k], 0).
    """
    wp = np.array(WAYPOINTS, dtype=float)
    x = np.array([wp[0, 0], wp[0, 1], -math.pi / 2, BATT_START])
    xs, us = [x], []
    seg = 0
    for _ in range(5000):
        p = x[:2]
        # advance to the segment whose end is farther than the lookahead
        while seg < len(wp) - 2 and np.linalg.norm(wp[seg + 1] - p) < lookahead:
            seg += 1
        a, b = wp[seg], wp[seg + 1]
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
        target = a + (b - a) * min(t + lookahead / np.linalg.norm(b - a), 1.0)
        if np.linalg.norm(wp[-1] - p) < 0.25:
            break
        alpha = math.atan2(target[1] - p[1], target[0] - p[0]) - x[2]
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        w = float(np.clip(2.0 * speed * math.sin(alpha) / lookahead, -w_max, w_max))
        u = np.array([speed, w])
        x = f(x, u, np.zeros(MDIM), dt)
        xs.append(x)
        us.append(u)
    us.append(np.zeros(UDIM))  # the last control is not used
    return np.array(xs), np.array(us), dt, "diffdrive pure-pursuit plan"
