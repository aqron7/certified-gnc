"""Monte Carlo volume of the certified set S as a fraction of the box B, with a Wilson 95% CI.

The set S is certified formally; only its volume is estimated by sampling.
"""
from __future__ import annotations

import math

import torch


def in_set(prob, x, rho):
    return (prob.V(x) <= rho) & prob.corridor.contains(x)


def certified_fraction(prob, rho, n: int = 2_000_000, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    lo, hi = prob.lo, prob.hi
    k = 0
    for _ in range(n // 200_000):
        x = lo + (hi - lo) * torch.rand(200_000, lo.numel(), generator=g, dtype=torch.float64)
        k += int(in_set(prob, x, rho).sum())
    p = k / n
    z = 1.96
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, (max(0.0, c - hw), min(1.0, c + hw))
