"""Neural controller pi(x) -> u (SPEC.md 4.2).

pi(x) = u_max * tanh((K x + net(x) - net(0)) / u_max): pi(0) = 0 exactly and |pi_i| < u_max.
K is an optional fixed linear prior (e.g. LQR). With the residual's Jacobian at 0 penalised during
training, the closed loop linearises to the prior's (fast, certifiable) local behaviour while the
network reshapes the large-signal response. ReLU MLP so that bound propagation stays tight.
"""
from __future__ import annotations

import torch
from torch import nn


def mlp(nin: int, hidden, nout: int) -> nn.Sequential:
    layers, d = [], nin
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, nout))
    return nn.Sequential(*layers)


class NeuralController(nn.Module):
    def __init__(self, hidden=(32, 32), u_max: float = 0.1, nx: int = 6, nu: int = 3, K=None):
        super().__init__()
        self.net = mlp(nx, hidden, nu)
        self.u_max = u_max
        self.register_buffer("x0", torch.zeros(1, nx))
        self.register_buffer("K", torch.zeros(nu, nx) if K is None else torch.as_tensor(K).float())

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) - self.net(self.x0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lin = x @ self.K.T.to(x.dtype)
        return self.u_max * torch.tanh((lin + self.residual(x)) / self.u_max)

    def residual_jacobian_at_zero(self) -> torch.Tensor:
        """d residual / dx at x = 0 (shape nu x nx), differentiable w.r.t. parameters."""
        x0 = self.x0.clone().requires_grad_(True)
        r = self.residual(x0).squeeze(0)
        rows = [torch.autograd.grad(r[i], x0, create_graph=True)[0].squeeze(0) for i in range(r.numel())]
        return torch.stack(rows)


def warm_start(controller: NeuralController, target, lo, hi, steps: int = 3000, n: int = 4096,
               lr: float = 1e-3, seed: int = 0) -> float:
    """Regress the controller onto a target policy (e.g. saturated PD) over the box.

    Returns the final mean squared error.
    """
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(controller.parameters(), lr=lr)
    dtype = next(controller.parameters()).dtype
    lo, hi = lo.to(dtype), hi.to(dtype)
    loss = torch.tensor(0.0)
    for _ in range(steps):
        x = lo + (hi - lo) * torch.rand(n, lo.numel(), generator=g, dtype=dtype)
        with torch.no_grad():
            y = torch.clamp(target(x), -controller.u_max, controller.u_max)
        loss = ((controller(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
