# Certified Neural Attitude Control: Specification

## 1. Goal

Train a neural attitude controller together with a neural Lyapunov function for a rigid
spacecraft with torque saturation, and formally verify (bound propagation, not sampling) a
region of attraction (ROA) for the discrete-time closed loop. Show that the certified ROA is
larger than the best certificate available for the classical MRP PD law at equal or lower
control effort.

Headline result: "certified ROA volume, learned vs. classical", with the certificate checked
by alpha-beta-CROWN / auto_LiRPA.

Reference: L. Yang, H. Dai, Z. Shi, C.-J. Hsieh, R. Tedrake, H. Zhang,
"Lyapunov-stable Neural Control for State and Output Feedback: A Novel Formulation", ICML 2024.
We follow its discrete-time formulation (no ODE integration inside the verifier).

## 2. Plant

State x = [sigma, omega] in R^6. sigma = MRP attitude error, omega = body rate (rad/s).

    sigma_dot = 1/4 [(1 - |sigma|^2) I + 2[sigma x] + 2 sigma sigma^T] omega
    J omega_dot = -omega x (J omega) + sat(u),     sat = per-axis clamp to +-u_max
    x_{t+1} = x_t + dt * f(x_t, sat(pi(x_t)))     (forward Euler, dt = 0.05 s)

Defaults (configs/attitude.yaml): J = diag(1.0, 1.2, 0.8), u_max = 0.1 N m,
box B = {|sigma_i| <= 0.4, |omega_i| <= 0.5}. The discrete map is the certified object.
Implemented and tested: src/cgnc/dynamics/attitude.py.

## 3. What gets certified

Find pi, V and the largest rho such that, with S_rho = {x in B : V(x) <= rho}:

1. V(0) = 0, V(x) > 0 for x != 0                       (by construction of V)
2. V(x_next) - (1 - kappa) V(x) <= 0 for all x in S_rho (decrease, kappa = 0.001 to 0.01)
3. x_next in B for all x in S_rho                       (invariance inside the verified box)

Condition 2 is required outside a small terminal box E = {|x_i| <= delta_i} around the origin
(linear relaxations cannot prove a non-strict inequality at a point where both sides vanish;
standard practice since Chang et al. 2019). Certified statement: every trajectory starting in
S_rho stays in S_rho and enters E in finite time. delta is reported with every result
(default: 1/32 of the search box half-width). Conditions are checked by auto_LiRPA (CROWN) with
input branch-and-bound, restricted to sub-boxes that can intersect S_rho. Where decrease holds,
V(x_next) <= rho follows, so the explicit V(x_next) <= rho check is only needed inside E.

Implementation notes found while building the verifier (Prompt 2):
- The textbook PD Lyapunov function V = 1/2 w^T J w + 2 kp ln(1 + |sigma|^2) has V_dot = -kd |w|^2,
  zero on {w = 0}: stability is by LaSalle, not strict decrease, and in discrete time V increases
  for one step there. It cannot be certified; the classical baseline is therefore the quadratic
  V = x^T P x of the linearized closed loop (A^T P A - P = -I), certified on the nonlinear,
  saturated system.
- Bounding V(x_next) - V(x) directly loses the cancellation between two nearly equal quadratics.
  For quadratic V the verifier uses the exact identity
  V(x_next) - V(x) = -x^T Q x + 2 (A x)^T P n + n^T P n,  n = x_next - A x,
  bounding the residual n (CROWN handles its linear part exactly) against the exact box minimum
  of x^T Q x. The neural V needs an analogous treatment near the origin (Prompt 6 risk).

## 4. Modules and contracts

### 4.1 dynamics/ (done)
`AttitudePlant(inertia, u_max, dt)`: `f(x, u)`, `step(x, u)`, `rollout(x0, policy, steps)`.
Batched over leading dims, pure torch ops (traceable by auto_LiRPA).

### 4.2 models/controller.py
`NeuralController(hidden, u_max)`: ReLU MLP, output `u_max * tanh(net(x) - net(0))` so that
pi(0) = 0 exactly and |u| <= u_max. Warm start by regression onto the PD law.

### 4.3 models/lyapunov.py
`NeuralLyapunov(hidden, eps)`: V(x) = |phi(x) - phi(0)|_1 + x^T (eps I + R^T R) x.
Positivity and V(0) = 0 hold by construction. Must expose `forward(x) -> (...,)`.

### 4.4 train/
- `loss.py`: decrease-violation hinge on samples with V(x) <= rho, ROA-growth term pushing rho
  up against the box boundary, small weight decay. Returns (loss, diagnostics).
- `sampler.py`: uniform box samples + PGD adversarial points on the violation + verifier
  counterexamples (replay buffer).
- `train.py` (CLI): `python -m cgnc.train.train --config configs/attitude.yaml`. Loop:
  train N steps, call verifier on current rho, add counterexamples, grow rho when verified.
  Checkpoints to `checkpoints/`, logs to `runs/` (CSV is fine).

### 4.5 verify/
- `crown.py`: wraps closed loop as `nn.Module` mapping x -> [V(x_next) - (1 - kappa) V(x),
  x_next - box_hi, box_lo - x_next, V(x) - rho]; uses auto_LiRPA (alpha-CROWN) with input
  splitting. `verify_level(...) -> (ok, counterexamples)`.
- `bisect.py`: largest certified rho by binary search.
- Every reported number must come from this module, never from sampling.

### 4.6 baselines/ and eval/
- PD (done) with its classical Lyapunov function; certify the largest level of that V with the
  same verifier (fair comparison: same box, same dt, same saturation).
- LQR on the linearization + quadratic V, certified the same way.
- `eval/`: certified ROA volume (Monte Carlo fraction of B inside S_rho, reported with
  confidence interval), rollouts, settling time, integral |u|. Plots: 2-D ROA slices
  (sigma_x vs omega_x etc.), trajectories, bar chart of certified volumes.

## 5. Data flow

    config -> plant -> (warm start pi from PD) -> train loop:
      samples (uniform + PGD + counterexamples) -> loss -> update pi, V
      every K steps: verify_level(rho) -> ok ? rho *= growth : add counterexamples
    -> bisect final rho -> eval (volume, rollouts, plots) -> results/ table

## 6. Success criteria

- M1: dynamics + PD baseline tested (done).
- M2: PD and LQR baselines certified by the verifier (numbers in results/baselines.md).
- M3: learned pi, V certified on a nontrivial level set.
- M4: certified ROA volume of the learned controller > best baseline, same effort budget.
- M5: write-up (docs/report.md): problem, method, verification setup, results, limitations.

## 7. Risks and how to handle them

- Verifier timeouts: shrink the box, use smaller nets (2x16), split sigma and omega boxes
  separately, or certify with a smaller kappa. Do not report unverified numbers.
- Forward Euler vs. real dynamics: the certificate is for the discrete map. State this clearly;
  validate with RK4 rollouts as a sanity check only.
- MRP singularity at 360 deg: irrelevant inside the box (|sigma| <= 0.7).
- Scope creep: 6-DOF, perception, disturbances, and actuator dynamics are explicitly out of
  scope until M4 is done.
