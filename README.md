# certified-gnc

Neural attitude control for a saturated rigid spacecraft, with a formally verified region of
attraction (Lyapunov certificate checked by bound propagation with auto_LiRPA / alpha-beta-CROWN).

- SPEC.md: problem, certificate, module contracts, success criteria
- CLAUDE.md: rules for building with Claude Code
- PROMPTS.md: build order

Status: M1 done (dynamics, PD baseline, tests). Next: Prompt 2 (verifier on the PD baseline).

    pip install -e ".[dev]"
    python -m pytest -q
