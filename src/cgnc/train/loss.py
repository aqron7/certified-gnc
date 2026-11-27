"""Training objective (SPEC.md 4.4). Level fixed at rho = 1; V's shape is learned.

For samples x in the box B:
  dec  relu(V(x') - (1 - kappa) V(x) + margin) on {V(x) <= rho} outside the inner box E
  inv  relu(x' - hi) + relu(lo - x') on {V(x) <= rho}     (stay inside the verified box)
  roa  relu(V(x_t) - rho) on target samples x_t (scaled box): pushes the level set outward
The indicator {V(x) <= rho} is replaced by a sigmoid weight so gradients flow to V's shape.
"""
from __future__ import annotations

import torch


def certificate_loss(plant, pi, V, x, x_target, lo, hi, delta, rho=1.0, kappa=0.001,
                     margin=1e-3, w_inv=10.0, w_roa=1.0, temp=0.05):
    xn = plant.step(x, pi(x))
    v, vn = V(x), V(xn)
    w = torch.sigmoid((rho - v) / temp)                    # soft membership in S_rho
    outside_E = ((x.abs() > delta).any(-1)).to(x.dtype)
    dec = torch.relu(vn - (1 - kappa) * v + margin) * w * outside_E
    inv = (torch.relu(xn - hi) + torch.relu(lo - xn)).sum(-1) * w
    roa = torch.relu(V(x_target) - rho)
    loss = dec.mean() + w_inv * inv.mean() + w_roa * roa.mean()
    with torch.no_grad():
        hard = (v <= rho) & (outside_E > 0)
        viol = (vn - (1 - kappa) * v > 0) & hard
        diag = {
            "loss": float(loss),
            "dec": float(dec.mean()),
            "inv": float(inv.mean()),
            "roa": float(roa.mean()),
            "frac_violating": float(viol.float().mean()),
            "frac_in_set": float((v <= rho).float().mean()),
            "target_covered": float((V(x_target) <= rho).float().mean()),
        }
    return loss, diag


def violation(plant, pi, V, x, lo, hi, delta, rho=1.0, kappa=0.001):
    """Per-sample violation score (for PGD): >0 means a counterexample candidate."""
    xn = plant.step(x, pi(x))
    v, vn = V(x), V(xn)
    outside_E = (x.abs() > delta).any(-1)
    dec = (vn - (1 - kappa) * v) * outside_E
    inv = (xn - hi).clamp(min=0).sum(-1) + (lo - xn).clamp(min=0).sum(-1)
    in_set = torch.relu(rho - v) > 0
    return torch.where(in_set, torch.maximum(dec, inv), -torch.ones_like(v))
