# Main result: certified robust docking set, learned vs. LQR

**Config.** configs/docking.yaml.

- Plant: planar CW, n = 0.0011 rad/s, exact ZOH with dt = 2 s.
- Limits: u_max = 0.02 m/s^2, w_max = 3e-5 m/s^2.
- Box: |px| <= 10, -2 <= py <= 30, |v| <= 0.25.
- Corridor: 30 deg half-angle, 1 m at the port, look-ahead 15 s.
- E: |p| <= 0.25 m, |v| <= 0.02 m/s. kappa = 5e-4.

**Code.** Commit 9c79b44. Checkpoint checkpoints/neural.pt: 2x32 ReLU residual on the LQR(r = 1e6)
prior, trained 3k steps, then fine-tuned 8k steps at rho = 30.

**Verifier.** auto_LiRPA CROWN with input branch-and-bound, 20M boxes and 900 s per level,
geometric bisection, 6 levels per controller. Runs were sequential and uncontended.

**Certified statement.** For every x0 in S_rho and every disturbance sequence with
|w_i| <= w_max, the chaser stays in the corridor and the box and reaches E in finite time.

| Controller | V | certified rho | certified volume / box volume (95% CI) | levels tried |
|---|---|---|---|---|
| LQR r = 1e5 | own P | 0.155 | 1.82e-4 (1.64e-4, 2.02e-4) | 100.6 cex, 3.18 cex, 0.566 cex, 0.239 cex, 0.155 ok, 0.192 budget |
| LQR r = 1e6 | shared P | 0.184 | 1.23e-4 (1.09e-4, 1.39e-4) | 119.2 cex, 3.77 cex, 0.670 cex, 0.283 budget, 0.184 ok, 0.228 budget |
| LQR r = 1e7 | own P | none | 0 | 12 levels from 186.9 down to 2.9e-4, all cex |
| **LQR + neural residual** | shared P | **0.400** | **5.10e-4 (4.79e-4, 5.42e-4)** | 30 budget, 0.949 budget, 0.169 ok, 0.400 ok, 0.616 budget, 0.496 budget |

"cex" means a concrete counterexample, so the level is genuinely not robustly invariant.
"budget" means the run was inconclusive within the budget. The volume is a Monte Carlo fraction
(2M samples) of a formally certified set.

**Headline.**
- Under the same certificate (same P, corridor, box, E, W, budget), the learned controller
  certifies 2.2x the level and 4.1x the volume of LQR.
- Against the best LQR in the sweep (r = 1e5 with its own P), it certifies 2.8x the volume.
- M4 is met.

## Why LQR is capped and the learned controller is not

Sampling 2.5M states of B ∩ C under the shared P shows where each controller first fails
(sampled, not certified):

| Controller | first corridor exit | first decrease failure | first box exit |
|---|---|---|---|
| LQR r = 1e6 | V = 0.50 | V = 31.8 | V = 52.3 |
| LQR + neural | none below 38.9 | V = 31.8 | V = 44.8 |

LQR does not know the corridor. Near the port it lets lateral velocity carry it out, so no
certificate above V of about 0.5 exists for it. The learned controller pushes the first corridor
failure out by about 80x, to the point where the fixed V itself stops decreasing. Its certified
0.40 is limited by the verifier's budget, not by a known counterexample.

For LQR r = 1e7, small sets fail terminal invariance because the disturbance pushes the state
out. Larger sets fail decrease near E and then the corridor. No level is robustly invariant.

## Rollouts (empirical, 300 steps = 600 s, 1000 starts each, results/rollouts.json)

| Controller | start set | disturbance | corridor violations | box exits | reached E | median time to E | mean delta-v |
|---|---|---|---|---|---|---|---|
| LQR | LQR certified set | adversarial | 0% | 0% | 100% | 116 s | 0.078 m/s |
| LQR + neural | LQR certified set | adversarial | 0% | 0% | 100% | 70 s | 0.081 m/s |
| LQR + neural | neural certified set | adversarial | 0% | 0% | 100% | 88 s | 0.105 m/s |
| LQR | all of B ∩ C | adversarial | 0.6% | 1.9% | 100% | 428 s | 0.50 m/s |
| LQR + neural | all of B ∩ C | adversarial | 0.0% | 2.5% | 100% | 386 s | 0.55 m/s |

The adversarial disturbance is bang-bang, pushing outward in the corridor and toward the port.
Random-vertex disturbances give nearly identical numbers (see the json). Box exits from B ∩ C
are starts already moving outward near the box edge at up to 0.25 m/s.

Figure: results/docking_sets.png shows the v = 0 slice of both certified sets inside the
corridor, with sample adversarial trajectories.
