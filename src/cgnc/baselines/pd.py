"""Classical MRP feedback baseline: u = -kp * sigma - kd * omega (saturated by the plant).

Globally asymptotically stable without saturation (Schaub & Junkins, Lyapunov function
V = 1/2 w^T J w + 2 kp ln(1 + |sigma|^2)). Under saturation the certified region shrinks,
which is the gap the learned controller is meant to close.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PDController:
    kp: float = 0.6
    kd: float = 1.0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return -self.kp * x[..., :3] - self.kd * x[..., 3:]

    def lyapunov(self, x: torch.Tensor, inertia: tuple[float, float, float]) -> torch.Tensor:
        sigma, omega = x[..., :3], x[..., 3:]
        J = torch.tensor(inertia, dtype=x.dtype, device=x.device)
        return 0.5 * (J * omega * omega).sum(-1) + 2 * self.kp * torch.log1p((sigma * sigma).sum(-1))
