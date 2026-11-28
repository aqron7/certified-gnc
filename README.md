# certified-gnc

Neural attitude control for a saturated rigid spacecraft, with a formally verified region of
attraction (Lyapunov certificate checked by bound propagation with auto_LiRPA / alpha-beta-CROWN).

- SPEC.md: problem, certificate, module contracts, success criteria
- CLAUDE.md: rules for building with Claude Code
- PROMPTS.md: build order

Status: complete. Results in results/main.md, write-up in docs/report.md. Learned controller certified (0.5 rho_box) but below LQR (0.828).

    pip install -e ".[dev]"
    python -m pytest -q
