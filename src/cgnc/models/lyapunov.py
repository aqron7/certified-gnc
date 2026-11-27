"""Neural Lyapunov candidate (SPEC.md 4.3).

V(x) = |phi(x) - phi(0)|_1 + x^T (eps I + R^T R) x
- |.|_1 written as relu(a) + relu(-a) (exact under bound propagation).
- V(0) = 0 and V(x) >= eps |x|^2 hold by construction for every parameter value, which also
  gives the sound search box sqrt(rho / eps) used by the verifier.
"""
from __future__ import annotations

import torch
from torch import nn

from .controller import mlp


class NeuralLyapunov(nn.Module):
    def __init__(self, hidden=(32, 32), eps: float = 0.01, nx: int = 6, m: int = 8):
        super().__init__()
        self.phi = mlp(nx, hidden, m)
        self.R = nn.Parameter(0.1 * torch.randn(nx, nx))
        self.eps = eps
        self.register_buffer("x0", torch.zeros(1, nx))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.phi(x) - self.phi(self.x0)
        l1 = (torch.relu(a) + torch.relu(-a)).sum(-1)
        Rx = x @ self.R.T
        quad = self.eps * (x * x).sum(-1) + (Rx * Rx).sum(-1)
        return l1 + quad
