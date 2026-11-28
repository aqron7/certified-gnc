# CLAUDE.md

Project: certified robust neural docking. SPEC.md is the source of truth; PROMPTS.md is the
build order.

## Rules

- Every certified number comes from `crdv.verify`. Never report sampled safety as certified. If a
  level fails or hits budget, say so and record it.
- Keep the verified path traceable by auto_LiRPA: Linear, ReLU, Tanh, plain arithmetic. No
  in-place ops, no Python branching on tensor values, no `torch.where` on the verified path.
- The certified system is `CWPlant.step` with the disturbance at the vertices of W. Change plant,
  dt, box, corridor, E, W or saturation only together with SPEC.md and configs/docking.yaml.
- Baselines use the same verifier, certificate shape (same P), budget and config as the learned
  controller. Run timed verifications uncontended (one at a time, nothing else heavy running).
- float64 in tests and verification, float32 in training. Seed everything.
- Run `python -m pytest -q` before every commit. Add a test with every new module.
- No magic numbers in code; config in configs/*.yaml.
- Results go in results/*.md with the git commit and config.

## Commands

    pip install -e ".[dev,verify]"
    python -m pytest -q
    python -m crdv.train --config configs/docking.yaml --out checkpoints/neural.pt
    python -m crdv.run_cert --controller lqr
    python -m crdv.run_cert --controller neural --checkpoint checkpoints/neural.pt
