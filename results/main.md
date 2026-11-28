# Main result: certified robust docking set, learned vs. LQR

**Config.** configs/docking.yaml.

- Plant: planar CW, n = 0.0011 rad/s, exact ZOH with dt = 2 s.
- Limits: u_max = 0.02 m/s^2, w_max = 3e-5 m/s^2.
- Box: |px| <= 10, -2 <= py <= 30, |v| <= 0.25.
- Corridor: 30 deg half-angle, 1 m at the port, look-ahead 15 s.
- E: |p| <= 0.25 m, |v| <= 0.02 m/s. kappa = 5e-4.

**Code.** Commit 99b228a. Checkpoint checkpoints/neural.pt: 2x32 ReLU residual on the LQR(r = 1e6)
prior, trained 3k steps, then fine-tuned 8k steps at rho = 30.

**Verifier.** auto_LiRPA CROWN with input branch-and-bound, 20M boxes and 900 s per level,
geometric bisection. The corridor is checked directly and in the discrete-barrier form
g(x+) - lambda g(x) <= 0 with lambda in {0.9, 0.98}, which is sound (SPEC.md 3). Runs were
sequential and uncontended. Raw JSON for every run is in results/certs.jsonl.

**Certified statement.** For every x0 in S_rho and every disturbance sequence with
|w_i| <= w_max, the chaser stays in the corridor and the box and reaches E in finite time.

| Controller | V | certified rho | first failing level | certified volume / box volume (95% CI) |
|---|---|---|---|---|
| LQR r = 1e5 | own P | 0.173 | 0.182 cex | 2.20e-4 (2.00e-4, 2.41e-4) |
| LQR r = 1e6 | shared P | 0.254 | 0.298 budget, 0.351 cex | 2.16e-4 (1.96e-4, 2.37e-4) |
| LQR r = 1e7 | own P | none | every level from 186.9 to 2.9e-4 cex | 0 |
| **LQR + neural residual** | shared P | **2.645** | 3.464 cex | **1.31e-2 (1.30e-2, 1.33e-2)** |

"cex" means a concrete counterexample, so the level is genuinely not robustly invariant.
"budget" means the run was inconclusive. The volume is a Monte Carlo fraction (2M samples) of a
formally certified set.

**Headline.**
- Under the identical certificate (same P, corridor, box, E, W, verifier, budget), the learned
  controller certifies 10x the level and 61x the volume of LQR.
- Against the best LQR in the sweep, it certifies 60x the volume.
- Every bracket is closed by a genuine counterexample, so these are close to each controller's
  true limit under this certificate, not artifacts of the budget.
- On the v = 0 slice, the certified approach reaches about 6 m along the corridor, against
  about 2 m for LQR (results/docking_sets.png).

## Verifier history (same controllers)

The first certification used only the direct corridor check and gave neural 0.400 and LQR
(r = 1e6) 0.184. A profile of the undecided boxes showed 98% failing the corridor check on boxes
straddling the corridor boundary. That check must bound g(x+) over the whole box, including
points outside the corridor that are not in S. The discrete-barrier form bounds
g(x+) - lambda g(x) instead, which keeps the correlation between x and x+ and is sound for
points in the corridor. The learned controller's level 1.18 then verified in 8 s and 13k
boxes. Before, level 0.40 had taken 4.5M boxes. Both controllers were re-certified with the
new verifier.

## Why LQR is capped

Sampling 2.5M states of B ∩ C under the shared P shows where each controller first fails
(sampled, not certified):

| Controller | first corridor exit | first decrease failure | first box exit |
|---|---|---|---|
| LQR r = 1e6 | V = 0.50 | V = 31.8 | V = 52.3 |
| LQR + neural | none below 38.9 | V = 31.8 | V = 44.8 |

LQR does not know the corridor. Near the port it lets lateral velocity carry it out. For LQR
r = 1e7, small sets fail terminal invariance under the disturbance and larger ones fail
decrease and then the corridor, so no level works.

## Rollouts (empirical, 300 steps = 600 s, 1000 starts each, results/rollouts.json)

| Controller | start set | disturbance | corridor violations | box exits | reached E | median time to E | mean delta-v |
|---|---|---|---|---|---|---|---|
| LQR | LQR certified set | adversarial | 0% | 0% | 100% | 106 s | 0.084 m/s |
| LQR + neural | LQR certified set | adversarial | 0% | 0% | 100% | 80 s | 0.089 m/s |
| LQR | neural certified set | adversarial | 1.0% | 0% | 100% | 222 s | 0.212 m/s |
| LQR + neural | neural certified set | adversarial | 0% | 0% | 100% | 202 s | 0.227 m/s |
| LQR | all of B ∩ C | adversarial | 0.6% | 1.9% | 100% | 428 s | 0.50 m/s |
| LQR + neural | all of B ∩ C | adversarial | 0% | 2.5% | 100% | 386 s | 0.55 m/s |

The adversarial disturbance is bang-bang, pushing outward in the corridor and toward the port.
Random-vertex disturbances give nearly identical numbers. LQR leaves the corridor from 1% of
the learned controller's certified set, consistent with its counterexamples. Box exits from
B ∩ C are starts already moving outward near the box edge.
