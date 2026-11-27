# CLAUDE.md

Project: certified neural attitude control. Read SPEC.md first; it is the source of truth.
The build order is PROMPTS.md. Work on one prompt at a time.

## Rules

- Every certified number comes from `cgnc.verify`. Never report sampled stability as certified.
  If verification fails or times out, say so and record the attempted rho.
- Keep all closed-loop code traceable by auto_LiRPA: plain torch ops, ReLU/tanh only, no in-place
  ops, no Python branching on tensor values, no `torch.where` on the verified path.
- The certified system is the forward-Euler map in `AttitudePlant.step`. Do not change the plant,
  dt, box or saturation without updating SPEC.md and configs/attitude.yaml together.
- Baselines are certified with the same verifier, box, dt and saturation as the learned
  controller. Unfair comparisons are bugs.
- Use float64 in tests, float32 in training. Seed everything (`torch.manual_seed`).
- Run `python -m pytest -q` before every commit. Add a test with every new module.
- Config lives in configs/*.yaml; no magic numbers in code.
- Results tables go in results/*.md with the git commit hash and config used.

## Layout

    src/cgnc/dynamics   plant (done)
    src/cgnc/baselines  PD (done), LQR
    src/cgnc/models     NeuralController, NeuralLyapunov
    src/cgnc/train      loss, sampler, train CLI
    src/cgnc/verify     auto_LiRPA wrapper, level-set bisection
    src/cgnc/eval       Monte Carlo, plots
    tests/              pytest
    configs/            yaml
    results/            generated tables and figures

## Commands

    pip install -e ".[dev,verify]"
    python -m pytest -q
    python -m cgnc.train.train --config configs/attitude.yaml
    python -m cgnc.verify.bisect --checkpoint checkpoints/latest.pt
