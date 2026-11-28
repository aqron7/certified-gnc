# Certified Neural Attitude Control: Report

## 1. Problem

A rigid spacecraft with inertia J = diag(1.0, 1.2, 0.8) kg m^2 must be driven to zero attitude
error and zero body rate using reaction torques clamped per axis to |u_i| <= 0.1 N m. The state is
x = [sigma, omega] in R^6. Attitude is represented by modified Rodrigues parameters (MRPs), and the
dynamics are the standard MRP kinematics plus Euler's rigid-body equations. The certified object is
the forward-Euler discrete map x_{t+1} = x_t + dt f(x_t, sat(pi(x_t))) with dt = 0.05 s. Everything
lives in the box B = {|sigma_i| <= 0.4, |omega_i| <= 0.5}, which covers roughly +-90 deg per axis.

The question is whether a learned controller can carry a formally verified region of attraction
(ROA) larger than classical baselines under the same verifier, box, time step and saturation. Here
"formally verified" means proved by bound propagation, not estimated by sampling.

## 2. Method

### Certificate

For a Lyapunov candidate V and level rho, let S_rho = {x in B : V(x) <= rho}. The verifier proves,
for every x in S_rho:

1. invariance: x_next lies in B;
2. decrease: V(x_next) - (1 - kappa) V(x) <= 0 outside a small terminal box E around the origin,
   with kappa = 0.001;
3. V(x_next) <= rho on the part of S_rho inside E.

Together these imply that every trajectory starting in S_rho stays in S_rho and reaches E in finite
time. E is 1/32 of the search box half-width per axis. Excluding E is standard: linear relaxations
cannot prove a non-strict inequality at a point where both sides vanish.

### Verifier

auto_LiRPA computes CROWN linear bounds on input sub-boxes, with input branch and bound (splitting
along the widest normalized dimension). Each level gets a budget of 30M sub-boxes and 1800 s.
Bisection on rho finds the largest certified level. A sampling pass with 200k points runs first to
find genuine counterexamples cheaply.

For a quadratic V = x^T P x, the verifier never bounds V(x_next) - V(x) directly, because that
difference cancels two nearly equal quadratics and the CROWN bounds become useless near the origin.
It uses the exact identity

    V(x_next) - V(x) = -x^T Q x + 2 (A x)^T P n + n^T P n,     n = x_next - A x,

where A is the linearized closed loop and A^T P A - P = -Q. The residual n contains only the
nonlinear and saturation terms. It is bounded against the exact box minimum of x^T Q x. This
reformulation turned PD certification from an exhausted budget into seconds.

### Controllers

- **PD**: u = -kp sigma - kd omega with kp = 0.6, kd = 1.0.
- **LQR**: discrete LQR on the linearization (Q = diag(10 I, I), R = 100 I).
- **Learned**: pi(x) = u_max tanh((K x + net(x) - net(0)) / u_max), where K is the LQR gain and
  net is a 2x32 ReLU MLP residual. A penalty on the residual Jacobian at 0 keeps the local
  linearization close to LQR. Training uses a certificate loss (decrease hinge, invariance hinge,
  ROA growth) on uniform samples, PGD adversarial samples and a replay buffer of verifier
  counterexamples, followed by counterexample-guided fine-tuning.

### Certificate shape used for the comparison

All three controllers are certified with a quadratic V. For PD and LQR, P comes from their own
linearized closed loop. For the learned controller, V is fixed to the LQR P, so the learned and LQR
rows differ only in the policy. Certified ROA volume is the exact ellipsoid volume
(pi^3 / 6) rho^3 / sqrt(det P), divided by the box volume. The ellipsoid lies inside B for every
reported level.

## 3. Results

Results table with commit and config: results/main.md. Figure: results/roa_slices.png.

| Controller | certified rho / rho_box | certified volume / box volume |
|---|---|---|
| PD | 0.281 | 6.7e-5 |
| LQR | 0.828 | 1.02e-2 |
| LQR + neural residual (same LQR V) | 0.500 | 2.25e-3 |

The learned controller is certified on a nontrivial set, about 33 times the PD volume, but about
4.5 times smaller than LQR. The levels 0.5625, 0.625 and 0.75 of rho_box were inconclusive
within the budget. The full level 1.0 has a genuine counterexample. With V fixed to LQR's own
Lyapunov matrix, the certificate is tuned to LQR, and the neural residual mostly adds bound
looseness. Beating LQR here would need a certificate shaped to the learned policy, which did not
verify (section 4). The headline goal of a larger certified region than the best baseline is
therefore not met for this plant.

Empirical behaviour (1000 uniform initial states in B, 60 s rollouts) is in results/rollouts.json.
All three controllers settle from 100% of sampled states:

| Controller | median settling time | mean integral of abs(u) |
|---|---|---|
| PD | 22.9 s | 1.28 |
| LQR | 20.0 s | 1.35 |
| LQR + neural | 20.8 s | 1.36 |

The empirical basin is the whole box for every controller. The certified sets are much smaller.
The bottleneck is the verifier, not the closed loop.

## 4. What did not work

- **Classical PD Lyapunov function.** V = 1/2 omega^T J omega + 2 kp ln(1 + |sigma|^2) has
  V_dot = -kd |omega|^2, which is zero whenever omega = 0. Stability follows from LaSalle, not
  strict decrease, and in discrete time V increases for one step there. It fails at every level.
- **Neural Lyapunov function.** V = |phi(z) - phi(0)|_1 plus a quadratic term. The quadratic term
  was trained in one variant and fixed to the local linearization in another. Close to the origin
  this was verified, using an inner quadratic certificate from the policy's linearization. Further
  out, the learned V developed shallow valleys away from the origin. Fine-tuning plateaued at about
  1000 decrease violations per 1M samples, and the outer certificate always hit genuine
  counterexamples. This is why the comparison uses the fixed quadratic V.
- **Contended runs.** When verification runs shared the CPU, levels that later certified hit the
  time budget, and the results understated PD and LQR by 3x to 5x. All reported numbers come from
  sequential, uncontended runs with identical budgets.

## 5. Limitations

- The certificate covers the forward-Euler map at dt = 0.05 s, not the continuous dynamics. RK4
  rollouts are a sanity check only.
- The certificate holds only inside the box B. Attitudes beyond about 90 deg per axis are not
  covered.
- There are no disturbances, sensor noise, actuator dynamics or model error. The certified
  property is nominal.
- "Budget" outcomes are inconclusive. The true certifiable level of each controller may be higher
  than reported, and the gap between budget-limited levels depends on compute.
- Convergence is to the terminal box E, not to the origin. Inside E, the linearized closed loop is
  stable, but that is not part of the formal statement.

## 6. Next steps

1. Train the policy against the fixed LQR certificate with a verified-volume objective, rather
   than the sampled loss, so training optimizes what the verifier can prove.
2. Use a better verifier: alpha-beta-CROWN with optimized alpha and beta and GPU batching. Most
   inconclusive levels are budget-limited.
3. Use a piecewise-quadratic or SOS-seeded neural V that keeps the exact quadratic structure near
   the origin and adds learned shape only far from it.
4. Add bounded disturbance torque via a robust decrease condition, then output feedback with gyro
   and star-tracker noise.
