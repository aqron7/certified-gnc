# Certified Robust Neural Docking: Specification

## 1. Goal

Learn a docking controller for a chaser spacecraft on a V-bar final approach, and formally verify
(bound propagation, not sampling) a set of initial states from which the chaser, for every
bounded disturbance sequence:

- never leaves the approach corridor or the state box, and
- reaches a small terminal docking set in finite time.

Compare the certified set against LQR certified with the identical certificate shape, verifier,
corridor, box, disturbance bound, saturation and time step. Headline: certified robust docking
region, learned vs. LQR.

What is new relative to prior work (lit check, Nov 2026):

- Prior verified-docking benchmarks (2-D CW, including LQR plus a neural residual) certify
  nominal reachability or safety. DRL docking with Lyapunov barrier certificates (arXiv
  2405.14058) uses SMT and k-induction on a shrunken scenario.
- Certified explicit MPC under bounded disturbances (arXiv 2608.22458) handles disturbances
  and corridors with tightened constraints, but not learned policies.
- This project combines a robust ROA (every disturbance), a corridor safety constraint, and a
  learned policy certified by CROWN bound propagation, with an exact vertex reduction that
  removes the disturbance from branch and bound.

This is an incremental frontier contribution, not a new field.

## 2. Plant

x = [px, py, vx, vy] in the target LVLH frame (px radial, py along-track; m, m/s). Linear
Clohessy-Wiltshire dynamics, mean motion n = 0.0011 rad/s:

    px'' = 3 n^2 px + 2 n vy + a_x,     py'' = -2 n vx + a_y
    a = sat(u) + w,  sat = per-axis clamp to +-u_max,  w in W = [-w_max, w_max]^2

Certified map: x+ = Ad x + Bd (sat(pi(x)) + w), with the exact zero-order-hold discretization
(dt = 2 s). Defaults (configs/docking.yaml):

- u_max = 0.02 m/s^2 and w_max = 1e-4 m/s^2;
- box B: |px| <= 10, -2 <= py <= 30, |v_i| <= 0.25.

## 3. Certificate

Corridor (a velocity-augmented linear barrier with look-ahead k):

    +-(px + k vx) - c (py + k vy) <= x0,   c = tan(30 deg), x0 = 1 m, k = 15 s     (G x <= h)

Choosing k: on the barrier boundary, invariance needs the commanded acceleration to cancel the
closing rate within the look-ahead, |v| <= k u_max. So k >= v_max / u_max = 12.5 s. With k = 8 s
the corridor contained states that no controller can keep inside; this was found from the
learned controller's first counterexamples.

Set: S_rho = {x in B : G x <= h, x^T P x <= rho}, with P from A^T P A - P = -Q. Here A is the
unsaturated LQR closed loop and Q = diag(1 / scale^2). The same P is used for every controller.

Conditions, proved for every x in S_rho and every w in W:

1. x+ in B;
2. G x+ <= h;
3. V(x+) - (1 - kappa) V(x) <= 0 for x outside E = {|x_i| <= delta_i} (kappa = 5e-4);
4. V(x+) <= rho for x inside E.

Consequence: S_rho is robustly forward invariant, so the corridor is never violated, and every
trajectory enters E in finite time.

Three verifier tricks:

- **Vertex reduction (exact).** x+ is affine in w, and conditions 1, 2 are linear in x+ while V
  is convex. So the worst case over W is attained at its 4 vertices. The verifier checks
  vertices and branches only on x (4-D).
- **Structured decrease (exact).** V(x+) - V(x) = -x^T Q x + 2 (A x)^T P n + n^T P n, with
  n = x+ - A x. This is bounded against the exact box minimum of x^T Q x.
- **Barrier-form corridor check (sound, sufficient).** For x in C and lambda >= 0,
  g(x+) - lambda g(x) <= 0 implies g(x+) <= 0. A box passes row i if either the direct or a
  barrier-form bound is nonpositive (lambda in verify.corridor_lambdas).
- **Search box.** B is intersected with the exact bounding box of the ellipsoid {V <= rho}.

Verifier: auto_LiRPA CROWN with input branch and bound, a fixed box and time budget per level,
and geometric bisection on rho. The volume of S_rho is reported as a Monte Carlo fraction of B
with a Wilson 95% CI. The set is formal; only its volume is sampled.

## 4. Modules

    src/crdv/plant.py     CWPlant (ZOH, ReLU saturation, disturbance vertices), Corridor
    src/crdv/lqr.py       dlqr, dlyap, QuadraticV, LinearPolicy
    src/crdv/setup.py     config -> Problem (plant, corridor, box, E, K, A, P, Q, kappa)
    src/crdv/verify.py    RobustCertificate, verify_level, bisect
    src/crdv/volume.py    Monte Carlo volume of S_rho with CI
    src/crdv/models.py    NeuralController: u_max tanh((K x + net(x/s) - net(0)) / u_max)
    src/crdv/train.py     hinge on all certificate conditions at all vertices, uniform + PGD
                          samples of S_rho, replay, geometric rho growth
    src/crdv/run_cert.py  CLI: certify lqr | neural, JSON with commit, config, attempts
    src/crdv/eval.py      rollouts under worst-case and random disturbances, plots

## 5. Success criteria

- M1: plant, corridor, verifier and tests.
- M2: LQR certified; best over an r sweep is the baseline.
- M3: learned controller certified with the same certificate.
- M4: learned certified volume > best LQR certified volume.
- M5: results/main.md and docs/report.md.

## 6. Risks

- **Corridor apex.** The corridor is only 1 m wide at the port, and the disturbance acts there.
  E must fit inside the corridor and absorb the disturbance. Check with a sampled sanity test
  before any long run.
- **Verifier resolution at the corridor boundary.** The branch-and-bound only discharges boxes
  that straddle G x = h if the controller keeps a strict margin. Train with a corridor margin.
- **Linear CW only.** Valid for close proximity (tens of metres). Not a model of large
  separations, attitude coupling or plume impingement.
