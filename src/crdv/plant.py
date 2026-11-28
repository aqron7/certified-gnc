"""Planar Clohessy-Wiltshire relative motion, exact zero-order-hold discretization.

State x = [px, py, vx, vy]: px radial (R-bar), py along-track (V-bar), metres and m/s, in the
target's LVLH frame. The chaser docks at the origin approaching along +py.

    px'' = 3 n^2 px + 2 n py' + a_x
    py'' = -2 n px' + a_y
    a = sat(u) + w,   sat = per-axis clamp to +-u_max,   |w_i| <= w_max (bounded disturbance)

Certified map: x+ = Ad x + Bd (sat(u) + w), with (Ad, Bd) the exact ZOH discretization of the
linear CW model over dt. sat is written with ReLUs so auto_LiRPA traces it.
"""
from __future__ import annotations

import torch
from torch import nn


def cw_continuous(n: float, dtype=torch.float64):
    Ac = torch.zeros(4, 4, dtype=dtype)
    Ac[0, 2] = 1.0
    Ac[1, 3] = 1.0
    Ac[2, 0] = 3 * n * n
    Ac[2, 3] = 2 * n
    Ac[3, 2] = -2 * n
    Bc = torch.zeros(4, 2, dtype=dtype)
    Bc[2, 0] = 1.0
    Bc[3, 1] = 1.0
    return Ac, Bc


def zoh(Ac: torch.Tensor, Bc: torch.Tensor, dt: float):
    """Exact ZOH via the augmented matrix exponential."""
    nx, nu = Bc.shape
    M = torch.zeros(nx + nu, nx + nu, dtype=Ac.dtype)
    M[:nx, :nx] = Ac * dt
    M[:nx, nx:] = Bc * dt
    E = torch.linalg.matrix_exp(M)
    return E[:nx, :nx].clone(), E[:nx, nx:].clone()


class CWPlant(nn.Module):
    def __init__(self, n: float, dt: float, u_max: float, w_max: float):
        super().__init__()
        self.n, self.dt, self.u_max, self.w_max = n, dt, u_max, w_max
        Ac, Bc = cw_continuous(n)
        Ad, Bd = zoh(Ac, Bc, dt)
        self.register_buffer("Ac", Ac)
        self.register_buffer("Bc", Bc)
        self.register_buffer("Ad", Ad)
        self.register_buffer("Bd", Bd)

    def saturate(self, u):
        m = self.u_max
        return u - torch.relu(u - m) + torch.relu(-u - m)

    def step(self, x, u, w=None):
        a = self.saturate(u)
        if w is not None:
            a = a + w
        return x @ self.Ad.T.to(x.dtype) + a @ self.Bd.T.to(x.dtype)

    def w_vertices(self, dtype=torch.float64) -> torch.Tensor:
        """The 4 vertices of the disturbance box W = [-w_max, w_max]^2."""
        s = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=dtype)
        return self.w_max * s

    def rollout(self, x0, policy, steps: int, w_seq=None):
        xs = [x0]
        x = x0
        for t in range(steps):
            w = None if w_seq is None else w_seq[t]
            x = self.step(x, policy(x), w)
            xs.append(x)
        return torch.stack(xs)


class Corridor:
    """Velocity-augmented approach corridor (a linear, relative-degree-1 barrier).

    Position cone |px| <= x0 + c py becomes, with look-ahead k (seconds),
        +-(px + k vx) - c (py + k vy) <= x0        i.e.  G x <= h.
    Summing the two rows gives py + k vy >= -x0 / c: no velocity-aware overshoot past the port.
    """

    def __init__(self, x0: float, half_angle_deg: float, lookahead: float, dtype=torch.float64):
        import math
        c = math.tan(math.radians(half_angle_deg))
        k = lookahead
        self.G = torch.tensor([[1.0, -c, k, -c * k], [-1.0, -c, -k, -c * k]], dtype=dtype)
        self.h = torch.tensor([x0, x0], dtype=dtype)

    def margin(self, x):
        """G x - h  (<= 0 inside)."""
        return x @ self.G.T.to(x.dtype) - self.h.to(x.dtype)

    def contains(self, x):
        return (self.margin(x) <= 0).all(dim=-1)
