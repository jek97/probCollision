# probCollision (Linux port)

Code for **S. Patil, J. van den Berg, R. Alterovitz, "Estimating Probability of Collision for Safe
Motion Planning under Gaussian Motion and Sensing Uncertainty", ICRA 2012**, ported from
Windows/Visual Studio/Callisto to a plain CMake build that runs on Linux.

The method estimates the probability that a nominal plan, executed with LQR feedback and a
Kalman filter, collides with an obstacle. It propagates the a priori state distributions
*conditioned on the previous stages being collision free* by truncating them against a local convex
region of free space at every stage.

Two experiments from the paper are included:

| Program | Paper | Robot |
|---|---|---|
| `lqgmp2d` (`ProbCollision/LQGMP/`) | Sec. V-A, Fig. 3 | car-like robot, 2nd-order dynamics, beacon sensing |
| `lqgmp3d` (`ProbCollision/LQGMP3D/`) | Sec. V-B, Fig. 4 | bevel-tip steerable needle on SE(3) |

## Build

Requirements: a C++17 compiler and CMake ≥ 3.10. No external libraries.

```bash
cd ProbCollision
cmake -S . -B build
cmake --build build -j
```

Plotting needs Python 3 with numpy and matplotlib.

## Run

The programs read their plan and environment files from the working directory, so run them from
the experiment folder (or pass `--path`, `--paths`, `--env`):

```bash
cd ProbCollision/LQGMP
../build/lqgmp2d test --samples 100000 --seed 1 --out /tmp/car   # all estimators on carPath1.txt
python3 ../scripts/plot_2d.py /tmp/car                           # Fig. 3a

cd ../LQGMP3D
../build/lqgmp3d test --samples 100000 --seed 1 --out /tmp/needle
python3 ../scripts/plot_3d.py /tmp/needle                        # Fig. 4a
```

Commands (both programs, `--help` lists all options):

| Command | What it does | Output |
|---|---|---|
| `test` | Monte Carlo, truncation (paper), LQG-MP and Boole on one plan | stdout, CSVs with `--out DIR` |
| `mc` | Monte Carlo with 50…3000 samples, `--runs` times each (Fig. 3c/4c) | `mc-car.txt` / `mc-needle.txt` → `scripts/plot_mc.py` |
| `stats` | all estimators on every plan in a file, mean errors and timings | `results.txt` |
| `rrt` | generate random nominal plans | plan file |

`results.txt` keeps the column order of the original files:
2D `truncate sampling lqgmp boole`, 3D `sampling truncate lqgmp boole`.

## What the port changed

* `windows.h` timer → `std::chrono` (`include/platform.h`); `rand()` → `std::mt19937_64` with `--seed`.
* Callisto collision queries → `include/geometry2d.h` / `include/geometry3d.h`
  (segment–obstacle intersection, point-in-obstacle, closest points in the whitened space).
* Callisto/GLUT drawing → CSV files + `scripts/plot_2d.py`, `scripts/plot_3d.py`, `scripts/plot_mc.py`.
* Hard-coded experiment selection in `main()` → command-line interface.
* The 3D convex-region query read one element past the end of the closest-pair array and compared
  float distances for exact equality; it now checks bounds and uses a 1e-9 tolerance.
* Small C++ standard fixes in `matrix.h` and `bsp2D.cpp`. Unused, Callisto-only helpers were removed.
  The Visual Studio project files are kept for reference but no longer maintained.

The algorithms themselves are unchanged in the port commit.

## Validation against the original

| Plan | Quantity | Original | This port |
|---|---|---|---|
| car, `carPath1.txt` | truncation estimate | 0.6887 (`LQGMP/mcplot.m`) | 0.688737 |
| | Monte Carlo | 0.6725 (paper), 0.671 (`mc-car.txt`) | 0.6719 (10⁵ samples) |
| needle, `needleTest.txt` | truncation estimate | 0.545 (paper, `LQGMP3D/mcplot.m`) | 0.544274 |
| | Monte Carlo | 0.524 (paper), 0.489 (`mc-needle.txt`) | 0.4885 (10⁵ samples) |

The deterministic estimates match the original to the printed precision, and the Monte Carlo
estimates match the authors' saved Monte Carlo runs. Note that the needle ground truth reported in
the paper (52.4 %) is not reproduced by the original code or by its saved output (48.9 %).

## Ubuntu note (3D plots)

If `plot_3d.py` fails with `cannot import name 'docstring'`, apt's `python3-matplotlib` is shadowing a
pip-installed matplotlib. The script works around it; otherwise use a virtual environment.
