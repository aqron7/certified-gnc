# Certified Robust Neural Docking: Report

## 1. Problem

A chaser spacecraft performs the last tens of metres of a V-bar approach to a target in low
Earth orbit. Relative motion follows the planar Clohessy-Wiltshire equations. Thrust
acceleration is limited to 0.02 m/s^2 per axis. An unknown bounded acceleration of up to
3e-5 m/s^2 per axis acts at every step, standing in for differential drag, J2, plume
interaction and thrust errors.

The chaser must stay inside a 30 deg approach corridor that is 1 m wide at the docking port.
The question is whether a learned controller can carry a formal guarantee that holds for every
disturbance sequence, and whether that guarantee covers more states than LQR's.

## 2. Certificate

The corridor is written as a linear barrier with a 15 s velocity look-ahead,

    +-(px + k vx) - c (py + k vy) <= x0,

so that it constrains where the chaser is heading as well as where it is. The look-ahead must
satisfy k >= v_max / u_max. Otherwise the corridor contains states no controller can keep
inside. Our first choice, k = 8 s, violated this. The learned controller's first verifier
counterexamples exposed it.

The certified set is S_rho = {x in box : G x <= h, x^T P x <= rho}. For every x in S_rho and
every disturbance in the bound, the verifier proves:

1. the next state is in the box;
2. the next state is in the corridor;
3. V decreases by a factor (1 - kappa) outside a small terminal box E;
4. V stays below rho inside E.

Hence S_rho is robustly invariant, so the corridor is never left, and every trajectory reaches
E in finite time.

Three reformulations make this tractable:

- **Disturbance vertices.** The next state is affine in the disturbance, the corridor and box
  conditions are linear, and V is convex. So the worst disturbance is always one of the 4
  corners of the disturbance box. The verifier checks 4 deterministic copies of the loop instead
  of branching over the disturbance, which keeps branch and bound in 4 dimensions.
- **Structured decrease.** V(x+) - V(x) = -x^T Q x + 2 (A x)^T P n + n^T P n, where n is the
  nonlinear and saturation residual. This avoids the cancellation of two nearly equal
  quadratics. The same identity was what made certification feasible in the attitude project.

Bounds come from auto_LiRPA (CROWN) with input branch and bound, a fixed budget per level, and
geometric bisection over rho.

## 3. Controllers

- **LQR** on the exact discrete CW model, swept over r = 1e5, 1e6, 1e7, each certified with its
  own P.
- **Learned**: u = u_max tanh((K x + net(x) - net(0)) / u_max), with K the LQR(r = 1e6) gain and
  net a 2x32 ReLU MLP. It was trained against the r = 1e6 certificate. The loss is the hinge of
  every certificate condition at every disturbance vertex, on uniform and PGD samples of the
  current set, with the level grown when no sampled violation remains. Training took a few
  minutes on CPU.

## 4. Results

See results/main.md for the table with commit and budgets.

| Controller | certified rho | first failing level | certified volume / box |
|---|---|---|---|
| best LQR (r = 1e5, own V) | 0.173 | 0.182 counterexample | 2.2e-4 |
| LQR r = 1e6 (shared V) | 0.254 | 0.351 counterexample | 2.2e-4 |
| LQR + neural (shared V) | 2.645 | 3.464 counterexample | 1.31e-2 |

The learned controller's certified set is 61x LQR's volume under the identical certificate,
and 60x the best LQR. Each bracket ends in a genuine counterexample, so these are close to the
true limits under this certificate. On the zero-velocity slice, the certified approach reaches
about 6 m along the corridor, against about 2 m for LQR.

LQR's limit is structural: it ignores the corridor and lets lateral velocity carry it out near
the port. In rollouts from the learned controller's certified set, LQR leaves the corridor 1% of
the time under adversarial disturbance, and the learned controller never does. From LQR's own
certified set, the learned controller docks faster (median 80 s vs 106 s) for about the same
delta-v.

One verifier change mattered more than anything else. In the first pass, 98% of undecided
boxes failed the corridor check on boxes straddling the corridor boundary. Checking the
discrete-barrier form g(x+) - lambda g(x) <= 0 is sound for states in the corridor and keeps the
correlation between x and x+. It raised the learned controller's certified level from 0.40 to
2.65, and LQR's from 0.18 to 0.25.

## 5. Limitations

- **Certified sets cover the last few metres.** About 6 m of approach at zero velocity, which
  is 1.3% of the box. The fixed LQR-shaped V stops decreasing near V = 32 for any controller, and
  the learned controller has a genuine counterexample at 3.46. Covering tens of metres needs a
  learned certificate shape.
- **Linear CW, planar, discrete time.** No attitude coupling, out-of-plane motion, navigation
  error or actuator dynamics. The certificate covers the ZOH map.
- **Additive acceleration disturbance only.** Thrust-direction and magnitude errors are not
  modelled.
- **Brackets.** Each result is a [verified, counterexample] bracket from a bisection, not an
  exact maximum.

## 6. Next steps

1. Fine-tune the policy on the verifier's counterexamples at 3.46 to push its level toward
   the fixed V's decrease limit (about 32).
2. Learn the certificate: replace the fixed ellipsoid with a piecewise-quadratic V elongated
   along the approach axis, so the certified set can cover tens of metres.
3. Add an approach-speed limit near the port and a multiplicative thrust error. Both stay
   linear or convex in the disturbance, so the vertex reduction still applies.
4. Run a certified explicit MPC baseline (cf. arXiv 2608.22458) under the same verifier, the
   strongest classical constraint-aware comparison.
