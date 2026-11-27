"""Rigid-body attitude dynamics in modified Rodrigues parameters (MRPs).

State x = [sigma (3), omega (3)] in R^6, batched as (..., 6).
  sigma : MRP of the attitude error (body w.r.t. target), sigma = e * tan(theta / 4)
  omega : body angular rate, rad/s
Continuous dynamics:
  sigma_dot = 1/4 * [(1 - |sigma|^2) I + 2 [sigma x] + 2 sigma sigma^T] omega
  J omega_dot = -omega x (J omega) + sat(u)
Discrete system (the one we certify): x_next = x + dt * f(x, sat(u)), forward Euler.

Everything is plain torch arithmetic (no in-place ops, no data-dependent branching)
so that bound-propagation verifiers (auto_LiRPA / alpha-beta-CROWN) can trace it.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def skew(v: torch.Tensor) -> torch.Tensor:
    """[v x] for v of shape (..., 3) -> (..., 3, 3)."""
    z = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    return torch.stack(
        [
            torch.stack([z, -vz, vy], dim=-1),
            torch.stack([vz, z, -vx], dim=-1),
            torch.stack([-vy, vx, z], dim=-1),
        ],
        dim=-2,
    )


def mrp_kinematics_matrix(sigma: torch.Tensor) -> torch.Tensor:
    """B(sigma) with sigma_dot = 1/4 B(sigma) omega. Shape (..., 3, 3)."""
    s2 = (sigma * sigma).sum(-1, keepdim=True).unsqueeze(-1)
    eye = torch.eye(3, dtype=sigma.dtype, device=sigma.device).expand(sigma.shape[:-1] + (3, 3))
    outer = sigma.unsqueeze(-1) * sigma.unsqueeze(-2)
    return (1 - s2) * eye + 2 * skew(sigma) + 2 * outer


def quat_to_mrp(q: torch.Tensor) -> torch.Tensor:
    """Scalar-first unit quaternion (..., 4) -> MRP (..., 3) (shadow set not applied)."""
    return q[..., 1:] / (1 + q[..., :1])


def mrp_to_quat(sigma: torch.Tensor) -> torch.Tensor:
    s2 = (sigma * sigma).sum(-1, keepdim=True)
    return torch.cat([(1 - s2) / (1 + s2), 2 * sigma / (1 + s2)], dim=-1)


@dataclass
class AttitudePlant:
    inertia: tuple[float, float, float] = (1.0, 1.2, 0.8)
    u_max: float = 0.1
    dt: float = 0.05

    @property
    def nx(self) -> int:
        return 6

    @property
    def nu(self) -> int:
        return 3

    def _J(self, like: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.inertia, dtype=like.dtype, device=like.device)

    def saturate(self, u: torch.Tensor) -> torch.Tensor:
        return torch.clamp(u, -self.u_max, self.u_max)

    def f(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Continuous-time vector field with saturated torque. x: (...,6), u: (...,3)."""
        sigma, omega = x[..., :3], x[..., 3:]
        J = self._J(x)
        sigma_dot = 0.25 * (mrp_kinematics_matrix(sigma) @ omega.unsqueeze(-1)).squeeze(-1)
        h = J * omega
        omega_dot = (-torch.cross(omega, h, dim=-1) + self.saturate(u)) / J
        return torch.cat([sigma_dot, omega_dot], dim=-1)

    def step(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Forward-Euler step: the discrete-time system that is certified."""
        return x + self.dt * self.f(x, u)

    def rollout(self, x0: torch.Tensor, policy, steps: int) -> torch.Tensor:
        """Closed-loop trajectory, returns (steps + 1, ..., 6)."""
        xs = [x0]
        x = x0
        for _ in range(steps):
            x = self.step(x, policy(x))
            xs.append(x)
        return torch.stack(xs)
