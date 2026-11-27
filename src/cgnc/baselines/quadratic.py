"""Quadratic Lyapunov certificates from the linearized closed loop (the classical baseline).

For a policy with linearization u ~ K x at the origin, the discrete closed loop is
x_next ~ A_cl x with A_cl = I + dt (A_c + B_c K). P solves A_cl^T P A_cl - P = -Q.
V(x) = x^T P x is then certified on the full nonlinear, saturated discrete system.
"""
from __future__ import annotations

import torch
from torch import nn


def linear_plant(inertia, dt):
    """Continuous linearization of the MRP plant at x = 0: sigma_dot = w/4, J w_dot = u."""
    J = torch.tensor(inertia, dtype=torch.float64)
    Ac = torch.zeros(6, 6, dtype=torch.float64)
    Ac[:3, 3:] = 0.25 * torch.eye(3, dtype=torch.float64)
    Bc = torch.zeros(6, 3, dtype=torch.float64)
    Bc[3:, :] = torch.diag(1 / J)
    return Ac, Bc


def dlyap(A: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Solve A^T P A - P = -Q by vectorization (small n)."""
    n = A.shape[0]
    M = torch.eye(n * n, dtype=A.dtype) - torch.kron(A.T, A.T)
    P = torch.linalg.solve(M, Q.reshape(-1)).reshape(n, n)
    return 0.5 * (P + P.T)


def pd_gain(kp, kd):
    K = torch.zeros(3, 6, dtype=torch.float64)
    K[:, :3] = -kp * torch.eye(3, dtype=torch.float64)
    K[:, 3:] = -kd * torch.eye(3, dtype=torch.float64)
    return K


def dlqr(A, B, Q, R, iters=5000):
    """Discrete LQR by Riccati iteration: returns K with u = K x."""
    P = Q.clone()
    for _ in range(iters):
        K = -torch.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A + B @ K)
    return K


class QuadraticV(nn.Module):
    def __init__(self, P: torch.Tensor):
        super().__init__()
        self.register_buffer("P", P.double())

    def forward(self, x):
        return ((x @ self.P) * x).sum(-1)


class LinearPolicy(nn.Module):
    def __init__(self, K: torch.Tensor):
        super().__init__()
        self.register_buffer("K", K.double())

    def forward(self, x):
        return x @ self.K.T.to(x.dtype)
