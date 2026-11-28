# certified-rendezvous

A learned spacecraft docking controller (planar Clohessy-Wiltshire, saturated thrust) whose
behaviour is formally verified for every bounded disturbance. The certified set is a set of
starting states from which the chaser never leaves the approach corridor and always reaches the
docking set. Bounds are computed with auto_LiRPA (CROWN), and LQR is certified the same way as a
baseline.

- SPEC.md: problem, certificate, what is new, modules
- CLAUDE.md: rules for building with Claude Code
- PROMPTS.md: build order and status
- results/main.md: certified numbers with commit and config
- docs/report.md: write-up

Result: under an identical robust certificate, the learned controller certifies 61x the volume
of LQR (60x the best LQR in an r sweep). Its certified approach reaches about 6 m along the
corridor, against about 2 m for LQR. Each number is bracketed by a genuine counterexample. In
adversarial rollouts it never left the corridor. LQR did, from 1% of the learned controller's
certified set. Limitations are in docs/report.md.

    pip install -e ".[dev,verify]"
    python -m pytest -q
