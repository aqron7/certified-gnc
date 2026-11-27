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
        """Per-axis clamp written with ReLUs so bound propagation handles it exactly."""
        return u - torch.relu(u - self.u_max) + torch.relu(-u - self.u_max)

    def f(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Continuous-time vector field with saturated torque. x: (...,6), u: (...,3).

        Written with slices, products and concatenation only (no matmul on state-dependent
        matrices, no torch.cross) so that auto_LiRPA can bound it.
        """
        s1, s2, s3 = x[..., 0:1], x[..., 1:2], x[..., 2:3]
        w1, w2, w3 = x[..., 3:4], x[..., 4:5], x[..., 5:6]
        J1, J2, J3 = self.inertia
        ss = s1 * s1 + s2 * s2 + s3 * s3
        sw = s1 * w1 + s2 * w2 + s3 * w3
        c = 1 - ss
        # sigma x omega
        x1 = s2 * w3 - s3 * w2
        x2 = s3 * w1 - s1 * w3
        x3 = s1 * w2 - s2 * w1
        sd1 = 0.25 * (c * w1 + 2 * x1 + 2 * s1 * sw)
        sd2 = 0.25 * (c * w2 + 2 * x2 + 2 * s2 * sw)
        sd3 = 0.25 * (c * w3 + 2 * x3 + 2 * s3 * sw)
        us = self.saturate(u)
        # Euler: J w_dot = -(w x Jw) + u
        wd1 = ((J2 - J3) * w2 * w3 + us[..., 0:1]) / J1
        wd2 = ((J3 - J1) * w3 * w1 + us[..., 1:2]) / J2
        wd3 = ((J1 - J2) * w1 * w2 + us[..., 2:3]) / J3
        return torch.cat([sd1, sd2, sd3, wd1, wd2, wd3], dim=-1)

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
