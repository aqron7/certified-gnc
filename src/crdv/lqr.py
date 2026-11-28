"""Discrete LQR, discrete Lyapunov equation, quadratic V and linear policy."""
from __future__ import annotations

import torch
from torch import nn


def dlyap(A: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Solve A^T P A - P = -Q by vectorization."""
    n = A.shape[0]
    I = torch.eye(n * n, dtype=A.dtype)
    M = I - torch.kron(A.T, A.T)
    p = torch.linalg.solve(M, Q.reshape(-1))
    P = p.reshape(n, n)
    return (P + P.T) / 2


def dlqr(A, B, Q, R, iters: int = 20000, tol: float = 1e-12) -> torch.Tensor:
    """Return K with u = K x (sign included) from the discrete Riccati iteration."""
    P = Q.clone()
    for _ in range(iters):
        BtP = B.T @ P
        Kp = torch.linalg.solve(R + BtP @ B, BtP @ A)
        Pn = Q + A.T @ P @ (A - B @ Kp)
        Pn = (Pn + Pn.T) / 2
        if (Pn - P).abs().max() < tol * (1 + P.abs().max()):
            P = Pn
            break
        P = Pn
    return -torch.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


class QuadraticV(nn.Module):
    def __init__(self, P: torch.Tensor):
        super().__init__()
        self.register_buffer("P", P.double())

    def forward(self, x):
        return ((x @ self.P.to(x.dtype)) * x).sum(-1)


class LinearPolicy(nn.Module):
    def __init__(self, K: torch.Tensor):
        super().__init__()
        self.register_buffer("K", K.double())

    def forward(self, x):
        return x @ self.K.T.to(x.dtype)
