"""Formal verification. Contract (SPEC.md 4.5):
verify_level(controller, V, plant, rho, box) -> (ok, counterexamples)
Certifies, over every sub-box of the box intersecting {V <= rho}:
  V(x_next) - (1 - kappa) V(x) <= 0   and   x_next stays in the box,
using auto_LiRPA (alpha-CROWN) lower/upper bounds with input branch-and-bound.
The discrete closed loop is wrapped as a single nn.Module for the verifier.
"""
