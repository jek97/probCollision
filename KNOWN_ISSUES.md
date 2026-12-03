# Known issues in the original code, and how to fix them

This branch is a faithful port: the algorithms are unchanged, so it reproduces the paper's numbers
(see README.md). While comparing the code with the paper (Patil, van den Berg, Alterovitz,
ICRA 2012) we found the problems below. They are **not fixed here** on purpose. Each section
says where the problem is, what is wrong, how to fix it, and what the fix changed when we tried it.

Line numbers refer to this branch. "2D" = `ProbCollision/LQGMP/probcol.cpp` (car),
"3D" = `ProbCollision/LQGMP3D/probcol.cpp` (needle).

| # | Problem | Code | Effect of the fix (tried) |
|---|---|---|---|
| 1 | stage probability is a product of cdfs, not Boole's bound | 2D, 3D | < 1e-4 on the reference plans |
| 2 | the last stage of the plan is never tested | 2D, 3D | none on the reference plans |
| 3 | truncation relinearizes around a wrong point | 2D | car 0.688737 → 0.690272 |
| 4 | measurement Jacobian taken one stage early | 2D | car 0.690272 → 0.688331 (after 3) |
| 5 | Monte Carlo uses the linearized sensor | 2D | car Monte Carlo 0.672 → 0.660 |
| 6 | needle simulator and model disagree on the motion noise | 3D | needle Monte Carlo 0.4885 → 0.4940 |

Fixing them is a good idea if you want to use the method on your own system. If you only want the
paper's numbers, keep this branch as it is.

---

## 1. Per-stage probability: product instead of Boole's bound

**Where:** `lqgmpTruncation()`, 2D line 110 and 3D line 445: `ps *= ratio2;`

**Problem:** the paper bounds the probability that stage *k* is collision free with Boole's
inequality, `p_k ≥ 1 − Σ_i (1 − cdf(α_i))`. The code multiplies the cdfs, `p_k = Π_i cdf(α_i)`.
That implicitly treats the constraints as independent. It is not a lower bound, so the estimate
is not guaranteed to be conservative.

**Fix:** accumulate the sum and return the clamped bound:

```cpp
double pfail = 0.0;
for (...) { ...; pfail += 1.0 - ratio2; }
return std::max(0.0, 1.0 - pfail);   // the sum can exceed 1
```

The same function already exists for the baseline: `probSuccessBoole()`, 2D line 49.

**Effect:** below 1e-4 on both reference plans (car 0.688737, needle 0.544274 → 0.544314). The
terms the product drops are second order, unless several constraints are tight at the same time.

## 2. The last stage is never evaluated

**Where:** `computeLQGMPTruncate()`, 2D loop at line 262, 3D loop at line 703:
`for (int k = 1; k < l; ++k)`

**Problem:** iteration *k* truncates (and tests) stage *k−1*. The loop ends at `k = l−1`, so the
final stage `l−1` is propagated into `y[l-1]`, `R[l-1]` but never tested. The paper's product runs
over all stages.

**Fix:** after the loop, query the convex region for stage `l−1` and multiply
`lqgmpTruncation(y[l-1] (+ nominal), R[l-1], ...)` into `ps`, as in the loop body.

**Effect:** none on the reference plans, which end in free space. It matters for plans that end
next to an obstacle.

## 3. (2D) Relinearization during truncation

**Where:** `computeLQGMPTruncate()`, 2D lines 275–284 ("Recompute Jacobians")

**Problem:** at each stage the code recomputes A, B, V, H, W around `x*_{k-1} + yDelta`:
* That point leaves out the accumulated mean shift `y[k-1]`.
* The gains `L` and `K` are still the ones `preprocess()` computed for the nominal Jacobians, so F
  mixes two linearizations.
* The paper linearizes only around the nominal plan.

The needle code (3D) does not relinearize.

**Fix:** delete lines 275–284 and use the `A[k]`, `B[k]`, `V[k]`, `H[k]`, `W[k]` that `preprocess()`
already filled in.

**Effect:** car estimate 0.688737 → 0.690272 (Monte Carlo 0.672).

## 4. (2D) Measurement Jacobian at the wrong stage

**Where:** `preprocess()`, 2D lines 136–146. In the same loop:
* `dhdx(x, u, H[k])` (line 144) and `dhdn` use `x = path[k-1].x`.
* The same mistake is repeated at line 283 inside the truncation loop.

**Problem:** `z_k` is measured at `x_k`, and the paper defines `H_t = ∂h/∂x (x*_t)`. The car's
beacon measurements are nonlinear in position, so evaluating at the previous stage gives a
different gain.

**Fix:** `dhdx(path[k].x, path[k].u, H[k]); dhdn(path[k].x, path[k].u, W[k]);`
(f-Jacobians stay at `k−1`).

**Effect:** car estimate 0.690272 → 0.688331, measured after fix 3.

## 5. (2D) Monte Carlo ground truth uses the linearized sensor

**Where:** `computePSSampling()`, 2D line 369: `z = H[k]*x_true + W[k]*n;`

**Problem:** the "ground truth" measures with the *linearized* beacon model, so it contains the
same linearization error as the estimators it is supposed to validate.

**Fix:** use the true sensor `h()`. It is already in `car2D.h` (line 60), but nothing calls it.
Change the update to use the innovation around the estimate:

```cpp
z = h(x_true, n);
Matrix<XDIM> xhat = path[k].x + x_est;           // absolute estimate
x_est = x_est + K[k] * (z - h(xhat, zeros<ZDIM,1>()));
```

(`x_est` is the deviation from the nominal plan; the gain can stay the one computed with `H[k]`.)

**Effect:** car Monte Carlo 0.672 → 0.660 (1e5 samples, standard error ≈ 0.0015). The analytical
estimate now overestimates by 2.8 points instead of 1.6.

## 6. (3D) Motion-noise scaling: simulator vs. model

**Where:**
* Model: `createABN()`, 3D line 63, called from `preprocess()` line 496.
* Simulator: `simulate()`, 3D line 573: `m = sampleGaussian(zeros<6,1>(), N[k-1]);`

**Problem:**
* **The model** treats `M` as the spectral density of continuous noise on the velocities and
  integrates it over a step: `N = (dt/6)(M + 4 e^{F dt/2} M e^{F dt/2 ᵀ} + A M Aᵀ) ≈ dt·M`.
  `N` is the covariance of the state *increment* over one step.
* **The simulator** draws `m ~ N(0, N[k-1])` but adds it to the *velocities* `v`, `w`. `stepT()`
  then integrates them over `dt`, so the state increment is `dt·m`, with covariance
  `dt²·N ≈ dt³·M`. With `dt = 0.25`, the simulator injects 16× less process noise than the
  model assumes.
* The paper (Sec. V-B) writes the noise covariance as τ²M, which matches neither.

**How it was found:** run the simulator with collisions disabled and compare the empirical position
covariance per stage with the model's unconditional covariance `R[k]` (computed in
`computeQuality()`). On needleTest.txt with 20 000 samples, the ratio of the traces was:

| Stage | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 | 36 | 40 | 44 | 48 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ratio | 1.01 | 0.99 | 0.99 | 1.01 | 1.05 | 1.04 | 0.99 | 0.91 | 0.84 | 0.77 | 0.71 | 0.66 | 0.62 |

P0 and the measurements dominate at first, so the gap shows up only gradually.

**Fix:** make the simulator inject the covariance that the model propagates. Draw the velocity
noise with covariance `N[k-1]/dt²` (≈ `M/dt`, the standard discretization of continuous white
noise):

```cpp
m = sampleGaussian(zeros<6,1>(), N[k-1] * (1.0/(dt*dt)));
```

Do not change the model instead: that would change the analytical estimate, which currently
matches the paper.

**Effect (tried):**

| | Original | With the fix |
|---|---|---|
| Covariance ratio at the end of the plan | 0.62 | 1.11 |
| Monte Carlo, needleTest.txt (10⁵ samples) | 0.4885 | 0.4940 |
| Truncation estimate (model side, unchanged) | 0.5443 | 0.5443 |
| Paper's Monte Carlo | 0.524 | 0.524 |

The scaling error is real and the fix removes it, but it is **not** the main reason why the
needle Monte Carlo (≈ 0.49) is lower than the paper's 0.524. After the fix, the simulator spreads
about 10% *more* than the model from stage 12 on. That points to linearization error on SE(3):
rotation errors turn into position errors nonlinearly, and the linear model does not capture this.
The paper's 0.524 may come from a different version of the code or of the plan.

## Not a bug, but worth knowing

* **NaN on some needle plans.** The per-constraint mean/covariance shifts are summed (paper
  Sec. III-C, so the result does not depend on the order). When constraints overlap, the summed
  covariance reductions can exceed the variance that is there, so the covariance becomes
  indefinite. This happens on 2 of the 21 plans in `needlePathX.txt`. A fix would be to apply the
  constraints sequentially, or to project R back onto the PSD cone; both change the method.
* **The truncation formulas in the paper have a sign error.** In the 1D truncated-Gaussian mean
  and variance (paper Eqs. for the mean and variance of the truncated Gaussian), the signs of the
  λσ and αλ terms are flipped. The code (`truncate()` in `LQGMP/common.h`) uses the correct
  formulas.
