# Main result: certified ROA, learned vs. classical

Config: configs/attitude.yaml (baselines) and configs/attitude_fixedV.yaml (learned controller).

- Plant: J = diag(1, 1.2, 0.8), u_max = 0.1 N m, dt = 0.05 s, box |sigma_i| <= 0.4,
  |omega_i| <= 0.5.
- Certificate: quadratic V = x^T P x on the nonlinear saturated forward-Euler map, kappa = 0.001,
  terminal box E = 1/32 of the search box (SPEC.md section 3).
- Verifier: auto_LiRPA CROWN with input branch-and-bound, 30M boxes and 1800 s per level,
  uncontended sequential runs.
- Code: baselines at commit 4ae6197, learned controller at 3cd53cd. Checkpoint
  checkpoints/fixedv_ft.pt.

| Controller | V | certified rho | rho / rho_box | certified volume / box volume (exact) | levels tried |
|---|---|---|---|---|---|
| PD (kp 0.6, kd 1.0) | own linearisation P | 0.6439 | 0.281 | 6.73e-5 | 1.0 cex, 0.5 cex, 0.25 ok, 0.375 budget, 0.3125 budget, 0.281 ok, 0.297 budget |
| LQR (q_sigma 10, q_omega 1, r 100) | LQR P | 6.1444 | 0.828 | 1.02e-2 | 1.0 budget, 0.5 ok, 0.75 ok, 0.875 budget, 0.8125 ok, 0.844 budget, 0.828 ok |
| LQR + neural residual (2x32 ReLU) | same LQR P | 3.7098 | 0.500 | 2.25e-3 | 1.0 cex, 0.5 ok, 0.75 budget, 0.625 budget, 0.5625 budget |

"cex" means a concrete counterexample, so the level genuinely fails. "budget" means the run was
inconclusive within 30M boxes and 1800 s.

Rollouts (1000 uniform initial states in the box, 60 s, results/rollouts.json):

| Controller | settled | median settling time | mean integral of abs(u) |
|---|---|---|---|
| PD | 100% | 22.9 s | 1.28 |
| LQR | 100% | 20.0 s | 1.35 |
| LQR + neural | 100% | 20.8 s | 1.36 |

## Reading

- M3 is met. The learned controller carries a formal certificate on a nontrivial level set,
  33x the PD volume.
- M4 is not met. Under the identical LQR-shaped certificate, the learned controller certifies
  about 4.5x less volume than LQR itself. With V fixed to LQR's own P, the certificate favors
  LQR by construction, and the learned residual only adds bound looseness. A learned V that
  could exploit the residual did not verify (SPEC.md and docs/report.md).
- All three controllers recover from every sampled state, so the certified sets are
  verifier-limited, not dynamics-limited.

Figure: results/roa_slices.png shows (sigma_x, omega_x) slices of the three certified sets.
