# Build sequence (Claude Code prompts)

Paste one prompt at a time. Each ends with tests passing and a commit.

**Prompt 1 (done).** Dynamics and PD baseline: `AttitudePlant` in MRPs with saturation and
forward Euler, `PDController` with its classical Lyapunov function, tests for equilibrium,
quaternion consistency, energy conservation, saturation and PD convergence.

**Prompt 2. Verifier plumbing on the baseline.**
"Read SPEC.md 3 and 4.5. Install auto_LiRPA. Implement `src/cgnc/verify/crown.py` and
`bisect.py` for a generic (policy, V) pair. First certify the PD controller with its classical
Lyapunov function: find the largest rho such that the decrease and box-invariance conditions hold
on {V <= rho} within the box. Use input branch-and-bound with a configurable split budget and
timeout. Add a test on a 2-D toy system (damped pendulum) where the answer is known. Write the PD
result to results/baselines.md."

**Prompt 3. Neural models.**
"Implement `NeuralController` and `NeuralLyapunov` exactly per SPEC.md 4.2 and 4.3. Tests:
pi(0) = 0, |pi| <= u_max, V(0) = 0, V(x) >= eps |x|^2 on random points, and that both modules
trace through auto_LiRPA `BoundedModule` without errors. Add a warm-start function that fits the
controller to the PD law by regression."

**Prompt 4. Training loop.**
"Implement `train/loss.py`, `train/sampler.py` and `train/train.py` per SPEC.md 4.4: uniform plus
PGD adversarial samples, a replay buffer for verifier counterexamples, the decrease hinge on the
current level set, ROA growth, and a verify-every-K-steps loop that grows rho only after the
verifier passes. Log to runs/ as CSV and checkpoint to checkpoints/. Smoke test: 200 steps on a
shrunken box run in under a minute and the loss decreases."

**Prompt 5. LQR baseline.**
"Add LQR on the linearization at the origin (discrete-time, same dt), quadratic V = x^T P x, and
certify it with the same verifier and box. Add to results/baselines.md."

**Prompt 6. Full run and certification.**
"Train the learned controller on the full box, bisect the final rho with the verifier, and
produce results/main.md: certified ROA volume (Monte Carlo fraction of the box with 95% CI) for
learned, PD and LQR, plus settling time and integral |u| from 1000 rollouts. If verification
times out, reduce network width or the box per SPEC.md 7 and document the change."

**Prompt 7. Figures and write-up.**
"Generate figures in results/: 2-D ROA slices for each controller, sample trajectories,
certified-volume bar chart. Write docs/report.md (2 to 4 pages): problem, method,
verification setup, results, limitations (discrete-time certificate, box restriction,
no disturbances), and next steps."

## Stretch (only after M4)

- Bounded disturbance torque (robust decrease condition).
- Output feedback with a gyro and star-tracker noise model.
- Planar missile intercept versus proportional navigation with the same pipeline.
