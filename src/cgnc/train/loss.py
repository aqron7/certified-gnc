"""Training objective. Contract (SPEC.md 4.4):
For samples x in the box B and level rho:
  decrease violation  relu(V(f(x, pi(x))) - (1 - kappa) V(x))   on {V(x) <= rho}
  ROA growth          relu(rho - V(x)) on boundary samples of the target box (push level set outward)
Returns scalar loss and a dict of diagnostics (max violation, fraction violating).
"""
