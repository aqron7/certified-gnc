"""Counterexample-guided sampler. Contract (SPEC.md 4.4):
- Uniform samples in the box plus a buffer of adversarial points found by
  projected gradient ascent on the decrease violation, refreshed every N steps,
  plus counterexamples returned by the verifier (verify/crown.py).
"""
