# certified-rendezvous

A learned spacecraft docking controller (planar Clohessy-Wiltshire, saturated thrust) whose
behaviour is formally verified for every bounded disturbance. The certified set is a set of
starting states from which the chaser never leaves the approach corridor and always reaches the
docking set. Bounds are computed with auto_LiRPA (CROWN), and LQR is certified the same way as a
baseline.

- SPEC.md: problem, certificate, what is new, modules
- CLAUDE.md: rules for building with Claude Code
- PROMPTS.md: build order and status
- results/: certified numbers with commit and config

    pip install -e ".[dev,verify]"
    python -m pytest -q
