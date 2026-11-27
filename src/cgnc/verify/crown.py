"""Formal verification of a Lyapunov level set for a discrete-time closed loop.

Certificate (SPEC.md section 3). Given a closed-loop map g, a Lyapunov candidate V, a box B,
a level rho, a rate kappa and a small terminal box E around the origin, the verifier proves for
every x in S_rho = {x in B : V(x) <= rho}:

  (inv) g(x) in B and V(g(x)) <= rho                         (S_rho is forward invariant)
  (dec) V(g(x)) - (1 - kappa) V(x) <= 0   for x outside E     (strict decrease outside E)

Consequence: every trajectory starting in S_rho stays in S_rho and enters E in finite time
(V decreases geometrically outside E and is bounded below there by a positive constant).
E is excluded because linear bound relaxations cannot prove a non-strict inequality at a point
where both sides vanish; this is standard practice (e.g. Chang et al., Neural Lyapunov
Control, NeurIPS 2019). E's size is reported with every result.

Method: auto_LiRPA CROWN bounds on input sub-boxes, with input branch-and-bound. A sub-box is
discharged if it is provably outside S_rho (lower bound of V above rho) or both conditions hold
on all of it. Undecided boxes are split along their widest (normalized) dimension. Points are
also sampled to find concrete counterexamples quickly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from torch import nn

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm


def bounding_halfwidth_quadratic(P: torch.Tensor, rho: float) -> torch.Tensor:
    """Exact bounding box of {x : x^T P x <= rho}: |x_i| <= sqrt(rho (P^-1)_ii)."""
    return torch.sqrt(rho * torch.linalg.inv(P.double()).diagonal())


def bounding_halfwidth_floor(eps: float, rho: float, nx: int) -> torch.Tensor:
    """If V(x) >= eps |x|^2 then {V <= rho} lies in |x_i| <= sqrt(rho / eps)."""
    return torch.full((nx,), (rho / eps) ** 0.5, dtype=torch.float64)


class QuadraticDecrease(nn.Module):
    """Structured decrease term for V(x) = x^T P x around a linear closed loop x' ~ A x.

    With n(x) = g(x) - A x (the nonlinear and saturation residual) and A^T P A - P = -Q:
        V(g(x)) - V(x) = -x^T Q x + 2 (A x)^T P n(x) + n(x)^T P n(x)        (exact identity)
    The module returns D(x) = 2 (A x)^T P n + n^T P n + kappa x^T P x, so the decrease condition
    V(g(x)) - (1 - kappa) V(x) <= 0 is equivalent to D(x) <= x^T Q x. CROWN bounds the linear
    parts of n exactly, which avoids the cancellation in V(g(x)) - V(x).
    """

    def __init__(self, step: nn.Module, A: torch.Tensor, P: torch.Tensor, kappa: float):
        super().__init__()
        self.step = step
        self.register_buffer("A", A.double())
        self.register_buffer("P", P.double())
        self.kappa = kappa

    def forward(self, x):
        ax = x @ self.A.T
        n = self.step(x) - ax
        pn = n @ self.P
        return (2 * (ax * pn).sum(-1) + (n * pn).sum(-1)
                + self.kappa * ((x @ self.P) * x).sum(-1)).reshape(-1, 1)


def min_sq_over_box(l: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact min of |x|^2 over boxes [l, u] (batched)."""
    m = torch.where((l <= 0) & (u >= 0), torch.zeros_like(l), torch.minimum(l * l, u * u))
    return m.sum(-1)


class CertificateModule(nn.Module):
    """x -> [V(x), V(g(x)) - (1 - kappa) V(x), V(g(x)), g(x)]  (shape (N, 3 + nx))."""

    def __init__(self, step: nn.Module, V: nn.Module, kappa: float, extra: nn.Module | None = None):
        super().__init__()
        self.step = step
        self.V = V
        self.kappa = kappa
        self.extra = extra

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.step(x)
        v = self.V(x).reshape(-1, 1)
        vn = self.V(xn).reshape(-1, 1)
        outs = [v, vn - (1 - self.kappa) * v, vn, xn]
        if self.extra is not None:
            outs.append(self.extra(x))
        return torch.cat(outs, dim=-1)


class ClosedLoop(nn.Module):
    """Wrap plant + policy as a module x -> plant.step(x, policy(x))."""

    def __init__(self, plant, policy):
        super().__init__()
        self.plant = plant
        self.policy = policy if isinstance(policy, nn.Module) else _FnModule(policy)

    def forward(self, x):
        return self.plant.step(x, self.policy(x))


class _FnModule(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


@dataclass
class VerifyResult:
    ok: bool
    status: str                      # "verified" | "counterexample" | "budget" | "resolution"
    rho: float
    boxes: int = 0
    seconds: float = 0.0
    counterexamples: torch.Tensor | None = None
    inner_box: list[float] = field(default_factory=list)


def _violations(out: torch.Tensor, x: torch.Tensor, rho: float, lo, hi, delta) -> torch.Tensor:
    """Boolean mask: sample points in S_rho violating the certificate."""
    v, dv, vn, xn = out[:, 0], out[:, 1], out[:, 2], out[:, 3:3 + x.shape[1]]
    in_set = v <= rho
    in_E = (x.abs() <= delta).all(dim=1)
    bad_inv = (vn > rho) | (xn < lo).any(dim=1) | (xn > hi).any(dim=1)
    bad_dec = (dv > 0) & ~in_E
    return in_set & (bad_inv | bad_dec)


def verify_level(
    step: nn.Module,
    V: nn.Module,
    box_lo: torch.Tensor,
    box_hi: torch.Tensor,
    rho: float,
    kappa: float = 0.001,
    inner_frac: float = 1 / 32,
    max_boxes: int = 2_000_000,
    batch: int = 8192,
    min_rel_width: float = 1 / 1024,
    n_samples: int = 200_000,
    method: str = "CROWN",
    timeout: float = 1800.0,
    seed: int = 0,
    search_halfwidth: torch.Tensor | None = None,
    quadratic: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    inner_delta: torch.Tensor | None = None,
) -> VerifyResult:
    """Prove (inv) and (dec) on S_rho; see module docstring.

    search_halfwidth: optional h with S_rho contained in {|x_i| <= h_i} (e.g. the exact bounding
    box of an ellipsoid level set, or sqrt(rho / eps) from a quadratic floor V >= eps |x|^2).
    Branch and bound then starts from B intersected with that box. This is sound only if the
    containment holds; callers must justify it (see bounding_halfwidth_* helpers).
    quadratic: optional (A, P, q_min) for V = x^T P x with A^T P A - P = -Q and Q >= q_min I.
    Then the decrease condition is checked in the structured form of QuadraticDecrease:
    ub D(x) <= q_min * min_box |x|^2. This is an exact reformulation, not an approximation.
    """
    t0 = time.time()
    dtype = torch.float64
    lo = box_lo.to(dtype)
    hi = box_hi.to(dtype)
    width = hi - lo
    s_lo, s_hi = lo, hi
    if search_halfwidth is not None:
        h = search_halfwidth.to(dtype)
        s_lo, s_hi = torch.maximum(lo, -h), torch.minimum(hi, h)
    # E = {|x_i| <= delta_i}; aligned with midpoint splits of the (symmetric) search box
    delta = inner_frac * (s_hi - s_lo) / 2 if inner_delta is None else inner_delta.to(dtype)
    extra = None
    if quadratic is not None:
        A_lin, P_lin, q_min = quadratic
        extra = QuadraticDecrease(step, A_lin, P_lin, kappa)
    cert = CertificateModule(step, V, kappa, extra).to(dtype)
    nx = lo.numel()

    # 1. cheap falsification by sampling
    g = torch.Generator().manual_seed(seed)
    xs = s_lo + (s_hi - s_lo) * torch.rand(n_samples, lo.numel(), generator=g, dtype=dtype)
    with torch.no_grad():
        bad = _violations(cert(xs), xs, rho, lo, hi, delta)
    if bad.any():
        return VerifyResult(False, "counterexample", rho, 0, time.time() - t0, xs[bad][:64],
                            delta.tolist())

    # 2. branch and bound
    bm = BoundedModule(cert, torch.zeros(1, lo.numel(), dtype=dtype), verbose=False)
    queue_lo = [s_lo.unsqueeze(0)]
    queue_hi = [s_hi.unsqueeze(0)]
    width = s_hi - s_lo
    nboxes = 0
    while queue_lo:
        L = torch.cat(queue_lo)
        U = torch.cat(queue_hi)
        queue_lo, queue_hi = [], []
        for i in range(0, L.shape[0], batch):
            l, u = L[i:i + batch], U[i:i + batch]
            nboxes += l.shape[0]
            if nboxes > max_boxes or time.time() - t0 > timeout:
                return VerifyResult(False, "budget", rho, nboxes, time.time() - t0, None,
                                    delta.tolist())
            c = (l + u) / 2
            ptb = PerturbationLpNorm(x_L=l, x_U=u)
            with torch.no_grad():
                lb, ub = bm.compute_bounds(x=(BoundedTensor(c, ptb),), method=method)
            outside = lb[:, 0] > rho
            inner = (l >= -delta).all(dim=1) & (u <= delta).all(dim=1)
            # x' in B for the whole box; V(x') <= rho then follows from decrease wherever
            # V(x) <= rho, so it only needs a separate check on boxes inside E
            in_box = (lb[:, 3:3 + nx] >= lo).all(dim=1) & (ub[:, 3:3 + nx] <= hi).all(dim=1)
            if quadratic is not None:
                dec_ok = ub[:, 3 + nx] <= q_min * min_sq_over_box(l, u)
            else:
                dec_ok = ub[:, 1] <= 0
            done = outside | (in_box & (dec_ok | (inner & (ub[:, 2] <= rho))))
            todo = ~done
            if not todo.any():
                continue
            l, u = l[todo], u[todo]
            rel = (u - l) / width
            # resolution limit: check centers for genuine counterexamples
            tiny = rel.max(dim=1).values < min_rel_width
            if tiny.any():
                ct = ((l[tiny] + u[tiny]) / 2)
                with torch.no_grad():
                    badc = _violations(cert(ct), ct, rho, lo, hi, delta)
                status = "counterexample" if badc.any() else "resolution"
                return VerifyResult(False, status, rho, nboxes, time.time() - t0,
                                    ct[badc][:64] if badc.any() else ct[:64], delta.tolist())
            d = rel.argmax(dim=1)
            mid = (l + u) / 2
            idx = torch.arange(l.shape[0])
            u1 = u.clone()
            u1[idx, d] = mid[idx, d]
            l2 = l.clone()
            l2[idx, d] = mid[idx, d]
            queue_lo += [l, l2]
            queue_hi += [u1, u]
    return VerifyResult(True, "verified", rho, nboxes, time.time() - t0, None, delta.tolist())
