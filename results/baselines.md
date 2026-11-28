# Certified baselines (uncontended runs, identical budget)

Config: configs/attitude.yaml (J = diag(1, 1.2, 0.8), u_max = 0.1 N m, dt = 0.05 s, box |sigma_i| <= 0.4,
|omega_i| <= 0.5). Certificate: quadratic V = x^T P x with A_cl^T P A_cl - P = -I for the linearised closed
loop, certified on the nonlinear saturated discrete system (SPEC.md section 3), kappa = 0.001, terminal
box E = 1/32 of the search box. Verifier: auto_LiRPA CROWN, input branch-and-bound, budget 30M boxes and
1800 s per level, bisection over rho. Code at commit 4ae6197.

| Controller | certified rho | rho / rho_box | certified volume / box volume (exact) | levels tried |
|---|---|---|---|---|
| PD (kp = 0.6, kd = 1.0) | 0.6439 | 0.281 | 6.73e-5 | 1.0 cex, 0.5 cex, 0.25 ok, 0.375 budget, 0.3125 budget, 0.281 ok, 0.297 budget |
| LQR (q_sigma = 10, q_omega = 1, r = 100) | 6.1444 | 0.828 | 1.02e-2 | 1.0 budget, 0.5 ok, 0.75 ok, 0.875 budget, 0.8125 ok, 0.844 budget, 0.828 ok |

"cex" = concrete counterexample (the level is genuinely not invariant/decreasing); "budget" = inconclusive
within the box and time budget (the true certifiable level may be higher). rho_box = largest level set of V
contained in the box.

Notes
- The textbook PD Lyapunov function (kinetic energy + 2 kp ln(1 + |sigma|^2)) is not strictly decreasing
  (LaSalle) and cannot be certified at any level; see SPEC.md.
- Early runs under CPU contention reported much smaller levels (PD 0.06, LQR 0.24 of rho_box) purely from
  timeouts. Only the uncontended numbers above are used.
