# Build sequence

1. **Plant and certificate (done).** CW ZOH plant with ReLU saturation and disturbance vertices,
   velocity-augmented corridor, LQR, dlyap, robust verifier with the vertex reduction and
   structured decrease, tests (ZOH vs fine Euler, closed CW orbit, corridor geometry, decrease
   identity, vertex dominance, verifier verifies a small level and finds a genuine
   counterexample at a large one).
2. **LQR baseline (done, results/main.md).** Certify LQR for an r sweep with
   identical budgets, uncontended. Best r is the baseline.
3. **Learned controller (done: 4.1x LQR certified volume).** Train with `crdv.train`, certify with `crdv.run_cert --controller
   neural`, same budget. If the top level fails, fine-tune on verifier counterexamples.
4. **Evaluation (done).** Rollouts from 1000 states of each certified set and of B ∩ C under worst-case
   (bang-bang adversarial) and random disturbances: corridor violations, docking time, delta-v.
   Figures: (py, px) slices of the certified sets with the corridor, sample trajectories.
5. **Write-up (done).** results/main.md (table with commit and config) and docs/report.md.

## Stretch

- Learned (non-quadratic) certificate once the fixed-P result is in.
- 3-D CW with an out-of-plane axis, approach-speed constraint near the port, thrust-direction
  errors as a multiplicative disturbance.
