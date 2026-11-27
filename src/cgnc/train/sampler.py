"""Counterexample-guided sampler (SPEC.md 4.4): uniform + PGD adversarial points + replay buffer."""
from __future__ import annotations

import torch

from .loss import violation


class Sampler:
    def __init__(self, lo, hi, buffer_size: int = 20000, seed: int = 0):
        self.lo, self.hi = lo, hi
        self.g = torch.Generator().manual_seed(seed)
        self.buffer = torch.empty(0, lo.numel(), dtype=lo.dtype)
        self.buffer_size = buffer_size

    def uniform(self, n: int, scale: float = 1.0) -> torch.Tensor:
        u = torch.rand(n, self.lo.numel(), generator=self.g, dtype=self.lo.dtype)
        return scale * (self.lo + (self.hi - self.lo) * u)

    def pgd(self, plant, pi, V, x0, delta, steps=10, step_size=0.02, **kw) -> torch.Tensor:
        x = x0.clone().requires_grad_(True)
        width = self.hi - self.lo
        for _ in range(steps):
            s = violation(plant, pi, V, x, self.lo, self.hi, delta, **kw).sum()
            (gx,) = torch.autograd.grad(s, x)
            with torch.no_grad():
                x += step_size * width * gx.sign()
                x.copy_(torch.maximum(torch.minimum(x, self.hi), self.lo))
        x = x.detach()
        with torch.no_grad():
            bad = violation(plant, pi, V, x, self.lo, self.hi, delta, **kw) > 0
        self.add(x[bad])
        return x

    def add(self, x: torch.Tensor):
        if x.numel() == 0:
            return
        self.buffer = torch.cat([self.buffer, x.to(self.buffer.dtype)])[-self.buffer_size:]

    def replay(self, n: int) -> torch.Tensor:
        if self.buffer.shape[0] == 0:
            return self.uniform(0)
        idx = torch.randint(0, self.buffer.shape[0], (min(n, self.buffer.shape[0]),),
                            generator=self.g)
        return self.buffer[idx]
