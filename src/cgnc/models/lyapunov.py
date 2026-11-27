"""Neural Lyapunov candidate (SPEC.md 4.3).

V(x) = |phi(z) - phi(0)|_1 + z^T (eps I + R^T R) z,   z = x / scale (scale = box half-widths)
- |.|_1 written as relu(a) + relu(-a) (exact under bound propagation).
- V(0) = 0 and V(x) >= eps |x|^2 hold by construction for every parameter value, which also
  gives the sound search box |x_i| <= scale_i sqrt(rho / eps) used by the verifier.
- R is initialised near I / sqrt(nx) so that the level set {V <= 1} starts roughly box-sized.
"""
from __future__ import annotations

import torch
from torch import nn

from .controller import mlp


class NeuralLyapunov(nn.Module):
    def __init__(self, hidden=(32, 32), eps: float = 0.01, nx: int = 6, m: int = 8, scale=None):
        super().__init__()
        self.phi = mlp(nx, hidden, m)
        with torch.no_grad():
            self.phi[-1].weight.mul_(0.1)
        self.R = nn.Parameter(torch.eye(nx) / nx ** 0.5 + 0.01 * torch.randn(nx, nx))
        self.eps = eps
        self.register_buffer("x0", torch.zeros(1, nx))
        self.register_buffer("scale", torch.ones(nx) if scale is None else torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / self.scale
        a = self.phi(x) - self.phi(self.x0)
        l1 = (torch.relu(a) + torch.relu(-a)).sum(-1)
        Rx = x @ self.R.T
        quad = self.eps * (x * x).sum(-1) + (Rx * Rx).sum(-1)
        return l1 + quad
