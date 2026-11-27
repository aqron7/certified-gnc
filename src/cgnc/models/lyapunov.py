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
    """See module docstring. Optional fixed quadratic P0 (x coordinates) and local-linear removal:

    with local=True the l1 term uses a = phi(z) - phi(0) - J0 z, J0 = d phi / dz at 0. For a ReLU
    network a == 0 on the activation region containing 0, so near the origin V = x^T P0 x + eps|z|^2
    exactly; choosing P0 from the prior's linearised closed loop makes local decrease automatic.
    Call freeze() before verification so J0 is a constant buffer (traceable by auto_LiRPA).
    """

    def __init__(self, hidden=(32, 32), eps: float = 0.01, nx: int = 6, m: int = 8, scale=None,
                 P0=None, local: bool = False):
        super().__init__()
        self.local = local
        self.register_buffer("P0", torch.zeros(nx, nx) if P0 is None else torch.as_tensor(P0).float())
        self.register_buffer("J0", torch.zeros(m, nx))
        self.register_buffer("frozen", torch.zeros(()))
        self.use_R = P0 is None
        self.phi = mlp(nx, hidden, m)
        with torch.no_grad():
            self.phi[-1].weight.mul_(0.1)
        self.R = nn.Parameter(torch.eye(nx) / nx ** 0.5 + 0.01 * torch.randn(nx, nx))
        self.eps = eps
        self.register_buffer("x0", torch.zeros(1, nx))
        self.register_buffer("scale", torch.ones(nx) if scale is None else torch.as_tensor(scale, dtype=torch.float32))

    def local_jacobian(self) -> torch.Tensor:
        with torch.enable_grad():
            z0 = self.x0.clone().requires_grad_(True)
            out = self.phi(z0).squeeze(0)
            create = torch.is_grad_enabled() and any(p.requires_grad for p in self.phi.parameters())
            rows = [torch.autograd.grad(out[i], z0, create_graph=create, retain_graph=True)[0]
                    .squeeze(0) for i in range(out.numel())]
        return torch.stack(rows)

    def freeze(self):
        with torch.no_grad():
            self.J0.copy_(self.local_jacobian().detach())
            self.frozen.fill_(1.0)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x
        z = x / self.scale.to(x.dtype)
        a = self.phi(z) - self.phi(self.x0.to(x.dtype))
        if self.local:
            J = self.J0 if bool(self.frozen) else self.local_jacobian()
            a = a - z @ J.T.to(x.dtype)
        l1 = (torch.relu(a) + torch.relu(-a)).sum(-1)
        quad = self.eps * (z * z).sum(-1) + ((xr @ self.P0.to(x.dtype)) * xr).sum(-1)
        if self.use_R:
            Rz = z @ self.R.T.to(x.dtype)
            quad = quad + (Rz * Rz).sum(-1)
        return l1 + quad
