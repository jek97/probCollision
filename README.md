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

2D only: `--dt T` sets the time step (default 0.2).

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
* `checkNaN` throws instead of calling `exit()`, so `stats` can skip a failing plan.

The algorithms themselves are unchanged in the port commit.

## Validation against the paper

| Plan | Paper | Quantity | Paper / original files | This port |
|---|---|---|---|---|
| car `carPath1.txt` | Fig. 3a | truncation estimate | 68.9 % (0.6887 in `mcplot.m`) | **0.688737** |
| | | Monte Carlo | 67.3 % (0.6725), 0.671 in `mc-car.txt` | 0.6711 (10⁶ samples) |
| car `carPath6.txt`, `--dt 0.3` | Fig. 3d | truncation estimate | 44.8 % | **0.447808** |
| | | Monte Carlo | 42.3 % | 0.4186 (10⁶ samples) |
| needle `needleTest.txt` | Fig. 4a | truncation estimate | 54.5 % | **0.544274** |
| | | Monte Carlo | 52.4 % (paper), 0.489 in `mc-needle.txt` | 0.4885 (10⁵ samples) |

```bash
cd ProbCollision/LQGMP   && ../build/lqgmp2d test --samples 1000000
                            ../build/lqgmp2d test --path carPath6.txt --dt 0.3 --samples 1000000
cd ../LQGMP3D            && ../build/lqgmp3d test --samples 100000
```

* All three analytical estimates reported in the paper are reproduced.
* The car Monte Carlo values are within 0.2–0.5 percentage points of the paper. The small remaining
  gap is probably due to the collision checks: Callisto (float, 3D boxes) is replaced by an exact 2D
  segment–polygon test.
* The needle Monte Carlo value in the paper (52.4 %) is not reproduced: the original code, and the
  authors' own saved runs in `LQGMP3D/mc-needle.txt`, give 48.9 %, which is what the port gives.
* The plan for the paper's second needle example (Fig. 4d, 43.9 % / 42.2 %) is not in the repository.

## Known behaviour of the original code (kept as is)

* **NaN on some needle plans.** On 2 of the 21 plans in `LQGMP3D/needlePathX.txt` the truncation makes
  the position covariance indefinite: the per-constraint variance reductions are summed, and
  overlapping constraints can remove more variance than exists. The original then stopped with
  "NaN values encountered!". The port reports the same error for `test`; `stats` writes
  `nan nan nan nan` for that plan, continues, and leaves it out of the averages.
* **Time step per plan.** `carPath6.txt` was generated with `dt = 0.3` (the original required editing
  `car2D.h`); pass `--dt 0.3`.

Problems found in the original code (not fixed here, to keep the paper's results) and how to fix
them are described in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Ubuntu note (3D plots)

If `plot_3d.py` fails with `cannot import name 'docstring'`, apt's `python3-matplotlib` is shadowing a
pip-installed matplotlib. The script works around it; otherwise use a virtual environment.
