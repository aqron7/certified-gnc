"""Largest certified level set by binary search on rho (SPEC.md 4.5)."""
from __future__ import annotations

import torch

from .crown import VerifyResult, verify_level


def max_sampled_V(V, box_lo, box_hi, n: int = 100_000, seed: int = 0) -> float:
    g = torch.Generator().manual_seed(seed)
    lo, hi = box_lo.double(), box_hi.double()
    xs = lo + (hi - lo) * torch.rand(n, lo.numel(), generator=g, dtype=torch.float64)
    with torch.no_grad():
        return float(V.double()(xs).max())


def certify_max_level(step, V, box_lo, box_hi, iters: int = 10, rho_hi: float | None = None,
                      log=print, **kw) -> tuple[float, list[VerifyResult]]:
    """Return the largest verified rho found (0.0 if none) and the log of attempts."""
    lo_r, hi_r = 0.0, rho_hi if rho_hi is not None else max_sampled_V(V, box_lo, box_hi)
    best = 0.0
    history: list[VerifyResult] = []
    # first try the top (cheap success if the whole box works)
    rho = hi_r
    for _ in range(iters):
        res = verify_level(step, V, box_lo, box_hi, rho, **kw)
        history.append(res)
        log(f"rho={rho:.6g} -> {res.status} ({res.boxes} boxes, {res.seconds:.1f}s)")
        if res.ok:
            best = max(best, rho)
            lo_r = rho
        else:
            hi_r = rho
        rho = (lo_r + hi_r) / 2
    return best, history
