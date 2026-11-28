"""Robust certificate for the disturbed, saturated docking loop (SPEC.md section 3).

Set: S = {x in B : G x <= h, V(x) <= rho}, V(x) = x^T P x, A^T P A - P = -Q (Q diagonal).
For every x in S and every disturbance w in W = [-w_max, w_max]^2:
  (box)   x+ in B
  (corr)  G x+ <= h
  (dec)   V(x+) - (1 - kappa) V(x) <= 0           for x outside E = {|x_i| <= delta_i}
  (term)  V(x+) <= rho                             for x inside E
Then S is robustly forward invariant (so the corridor is never left) and every trajectory reaches
E in finite time, for every disturbance sequence.

Vertex reduction (exact): for fixed x, x+(w) = F(x) + Bd w is affine in w. (box) and (corr) are
linear in x+, and V(x+) is convex in x+, so each condition holds for all w in W iff it holds at
the 4 vertices of W. The verifier checks the vertices only; it never branches on w.

Decrease uses the exact identity V(x+) - V(x) = -x^T Q x + 2 (A x)^T P n + n^T P n with
n = x+ - A x (A = LQR closed loop), so (dec) <=> D(x) := 2 (A x)^T P n + n^T P n + kappa V(x)
<= x^T Q x, and x^T Q x is minimised exactly over each sub-box (diagonal Q).

Bounds: auto_LiRPA CROWN with input branch-and-bound.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn


class RobustCertificate(nn.Module):
    """x -> [V(x), corridor margins of x (m), then per vertex j: D_j, V(x+_j), x+_j (nx), G x+_j - h (m),
    then per vertex j and lambda_k: (G x+_j - h) - lambda_k (G x - h) (m)].

    The last block is the discrete-barrier form of (corr): for x in C (G x <= h) and lambda >= 0,
    (G x+ - h)_i <= lambda (G x - h)_i <= 0, so a nonpositive upper bound on it proves row i on the
    whole box. Bounding the difference keeps the correlation between x and x+, which matters for
    boxes straddling the corridor boundary. It is a sufficient check used alongside the direct one.
    """

    def __init__(self, plant, policy, V, A, P, G, h, kappa, lambdas=()):
        super().__init__()
        self.plant, self.policy, self.V = plant, policy, V
        self.register_buffer("A", A.double())
        self.register_buffer("P", P.double())
        self.register_buffer("G", G.double())
        self.register_buffer("h", h.double())
        self.register_buffer("Wv", plant.w_vertices())
        self.kappa = kappa
        self.lambdas = tuple(float(l) for l in lambdas)
        assert all(l >= 0 for l in self.lambdas)

    def forward(self, x):
        u = self.policy(x)
        a = self.plant.saturate(u)
        base = x @ self.plant.Ad.T + a @ self.plant.Bd.T
        ax = x @ self.A.T
        v = self.V(x).reshape(-1, 1)
        gx = x @ self.G.T - self.h
        outs = [v, gx]
        combos = []
        for j in range(self.Wv.shape[0]):
            xn = base + self.Wv[j] @ self.plant.Bd.T
            n = xn - ax
            pn = n @ self.P
            D = 2 * (ax * pn).sum(-1) + (n * pn).sum(-1) + self.kappa * v.reshape(-1)
            gn = xn @ self.G.T - self.h
            outs += [D.reshape(-1, 1), self.V(xn).reshape(-1, 1), xn, gn]
            combos += [gn - lam * gx for lam in self.lambdas]
        return torch.cat(outs + combos, dim=-1)


def layout(nx: int, m: int, nv: int, nl: int = 0):
    """Column indices of RobustCertificate outputs."""
    per = 2 + nx + m
    base = 1 + m
    tail = base + nv * per
    cols = []
    for j in range(nv):
        o = base + j * per
        combo = [slice(tail + (j * nl + k) * m, tail + (j * nl + k + 1) * m) for k in range(nl)]
        cols.append(dict(D=o, Vn=o + 1, xn=slice(o + 2, o + 2 + nx), g=slice(o + 2 + nx, o + per),
                         combo=combo))
    return dict(V=0, gx=slice(1, 1 + m), vert=cols)


def min_quad_over_box(q: torch.Tensor, l: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact min over [l, u] of sum_i q_i x_i^2 (q >= 0). Not on the verified path."""
    m = torch.where((l <= 0) & (u >= 0), torch.zeros_like(l), torch.minimum(l * l, u * u))
    return (m * q).sum(-1)


@dataclass
class Result:
    ok: bool
    status: str        # verified | counterexample | budget | resolution
    rho: float
    boxes: int = 0
    seconds: float = 0.0
    counterexamples: torch.Tensor | None = None


def violations(out, x, rho, lo, hi, delta, qd, nx, m, nv):
    """Sample points in S violating any condition at any vertex."""
    L = layout(nx, m, nv)
    in_S = (out[:, L["V"]] <= rho) & (out[:, L["gx"]] <= 0).all(1)
    in_E = (x.abs() <= delta).all(1)
    q = x.new_zeros(x.shape[0], dtype=torch.bool)
    for c in L["vert"]:
        xn = out[:, c["xn"]]
        bad = (xn < lo).any(1) | (xn > hi).any(1) | (out[:, c["g"]] > 0).any(1)
        bad |= ~in_E & (out[:, c["D"]] > (x * x * qd).sum(-1))
        bad |= in_E & (out[:, c["Vn"]] > rho)
        q |= bad
    return in_S & q


def verify_level(plant, policy, V, A, P, Q, corridor, lo, hi, delta, rho, kappa,
                 max_boxes=5_000_000, batch=8192, min_rel_width=1 / 4096, n_samples=200_000,
                 timeout=900.0, seed=0, method="CROWN", lambdas=()) -> Result:
    from auto_LiRPA import BoundedModule, BoundedTensor
    from auto_LiRPA.perturbations import PerturbationLpNorm

    t0 = time.time()
    dt = torch.float64
    lo, hi, delta = lo.to(dt), hi.to(dt), delta.to(dt)
    qd = Q.diagonal().to(dt)
    cert = RobustCertificate(plant, policy, V, A, P, corridor.G, corridor.h, kappa, lambdas).to(dt)
    nx, m, nv = lo.numel(), corridor.G.shape[0], plant.w_vertices().shape[0]
    L = layout(nx, m, nv, len(cert.lambdas))

    # search box: B intersected with the bounding box of the ellipsoid {V <= rho}
    hw = torch.sqrt(rho * torch.linalg.inv(P.to(dt)).diagonal())
    s_lo, s_hi = torch.maximum(lo, -hw), torch.minimum(hi, hw)

    g = torch.Generator().manual_seed(seed)
    xs = s_lo + (s_hi - s_lo) * torch.rand(n_samples, nx, generator=g, dtype=dt)
    with torch.no_grad():
        bad = violations(cert(xs), xs, rho, lo, hi, delta, qd, nx, m, nv)
    if bad.any():
        return Result(False, "counterexample", rho, 0, time.time() - t0, xs[bad][:64])

    bm = BoundedModule(cert, torch.zeros(1, nx, dtype=dt), verbose=False)
    width = s_hi - s_lo
    Lq, Uq = [s_lo.unsqueeze(0)], [s_hi.unsqueeze(0)]
    nboxes = 0
    while Lq:
        Lc, Uc = torch.cat(Lq), torch.cat(Uq)
        Lq, Uq = [], []
        for i in range(0, Lc.shape[0], batch):
            l, u = Lc[i:i + batch], Uc[i:i + batch]
            nboxes += l.shape[0]
            if nboxes > max_boxes or time.time() - t0 > timeout:
                return Result(False, "budget", rho, nboxes, time.time() - t0)
            ptb = PerturbationLpNorm(x_L=l, x_U=u)
            with torch.no_grad():
                lb, ub = bm.compute_bounds(x=(BoundedTensor((l + u) / 2, ptb),), method=method)
            outside = (lb[:, L["V"]] > rho) | (lb[:, L["gx"]] > 0).any(1)
            inner = (l >= -delta).all(1) & (u <= delta).all(1)
            xqx_min = min_quad_over_box(qd, l, u)
            ok = torch.ones_like(outside)
            for c in L["vert"]:
                ok &= (lb[:, c["xn"]] >= lo).all(1) & (ub[:, c["xn"]] <= hi).all(1)
                row_ok = ub[:, c["g"]] <= 0
                for cs in c["combo"]:
                    row_ok |= ub[:, cs] <= 0
                ok &= row_ok.all(1)
                ok &= (ub[:, c["D"]] <= xqx_min) | (inner & (ub[:, c["Vn"]] <= rho))
            todo = ~(outside | ok)
            if not todo.any():
                continue
            l, u = l[todo], u[todo]
            rel = (u - l) / width
            tiny = rel.max(1).values < min_rel_width
            if tiny.any():
                ct = (l[tiny] + u[tiny]) / 2
                with torch.no_grad():
                    badc = violations(cert(ct), ct, rho, lo, hi, delta, qd, nx, m, nv)
                st = "counterexample" if badc.any() else "resolution"
                return Result(False, st, rho, nboxes, time.time() - t0,
                              ct[badc][:64] if badc.any() else ct[:64])
            d = rel.argmax(1)
            mid = (l + u) / 2
            idx = torch.arange(l.shape[0])
            u1 = u.clone()
            u1[idx, d] = mid[idx, d]
            l2 = l.clone()
            l2[idx, d] = mid[idx, d]
            Lq += [l, l2]
            Uq += [u1, u]
    return Result(True, "verified", rho, nboxes, time.time() - t0)


def bisect(fn, rho_hi: float, iters: int, rho_lo: float = 0.0, log=print, try_top=True,
           floor_frac: float = 1e-3):
    """Largest verified rho in [rho_lo, rho_hi]; fn(rho) -> Result.

    Geometric bisection (the plausible range spans orders of magnitude); with rho_lo = 0 the
    lower end starts at floor_frac * rho_hi. The top level is tried first.
    """
    import math
    best, hist = rho_lo, []
    lo_g = rho_lo if rho_lo > 0 else floor_frac * rho_hi
    rho = rho_hi if try_top else math.sqrt(lo_g * rho_hi)
    for k in range(iters):
        r = fn(rho)
        hist.append(r)
        log(f"rho={rho:.5g}: {r.status} {r.boxes} boxes {r.seconds:.1f}s")
        if r.ok:
            best, lo_g = rho, rho
            if k == 0 and try_top:
                break
        else:
            rho_hi = rho
        rho = math.sqrt(lo_g * rho_hi)
    return best, hist
