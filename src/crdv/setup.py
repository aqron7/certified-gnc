"""Build plant, corridor, LQR gain and the shared quadratic V from a config."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import yaml

from .lqr import QuadraticV, dlqr, dlyap
from .plant import Corridor, CWPlant


def load(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class Problem:
    cfg: dict
    plant: CWPlant
    corridor: Corridor
    lo: torch.Tensor
    hi: torch.Tensor
    delta: torch.Tensor
    K: torch.Tensor          # LQR gain, u = K x
    A: torch.Tensor          # LQR closed loop Ad + Bd K (unsaturated)
    Q: torch.Tensor          # diagonal Q of the Lyapunov equation
    P: torch.Tensor
    V: QuadraticV
    kappa: float


def build(cfg: dict) -> Problem:
    plant = CWPlant(cfg["n"], cfg["dt"], cfg["u_max"], cfg["w_max"]).double()
    c = cfg["corridor"]
    corridor = Corridor(c["x0"], c["half_angle_deg"], c["lookahead"])
    lo = torch.tensor(cfg["box"]["lo"], dtype=torch.float64)
    hi = torch.tensor(cfg["box"]["hi"], dtype=torch.float64)
    delta = torch.tensor(cfg["terminal"]["delta"], dtype=torch.float64)
    q = cfg["lqr"]
    Qx = torch.diag(torch.tensor([q["q_pos"]] * 2 + [q["q_vel"]] * 2, dtype=torch.float64))
    R = q["r"] * torch.eye(2, dtype=torch.float64)
    K = dlqr(plant.Ad, plant.Bd, Qx, R)
    A = plant.Ad + plant.Bd @ K
    s = torch.tensor(cfg["lyapunov_q_scale"], dtype=torch.float64)
    Q = torch.diag(1.0 / s ** 2)
    P = dlyap(A, Q)
    return Problem(cfg, plant, corridor, lo, hi, delta, K, A, Q, P, QuadraticV(P),
                   cfg.get("kappa", 0.001))
