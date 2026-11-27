"""Neural Lyapunov candidate. Contract (SPEC.md 4.3):
V(x) = |phi(x) - phi(0)|_1 + x^T (eps I + R^T R) x
- phi: ReLU MLP R^6 -> R^m; the l1 term keeps V piecewise linear plus quadratic,
  which bound propagation handles well; the quadratic term makes V(0) = 0 and V > 0 elsewhere.
- V(0) = 0 and V(x) >= eps |x|^2 hold by construction (no training needed for positivity).
"""
from __future__ import annotations

from torch import nn


class NeuralLyapunov(nn.Module):
    def __init__(self, hidden=(32, 32), eps: float = 0.01, nx: int = 6):
        super().__init__()
        raise NotImplementedError("Prompt 3 in PROMPTS.md")
